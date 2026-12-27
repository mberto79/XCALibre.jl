# Driver: step!/run! equivalence, step!(sim; dt), continuation and stops (every rank on one iteration) on every backend;
# region, divergence, contract, log
# files, WRITE, schedules, mesh changes and SIGINT on the CPU. Fingerprints check continuation for every cell.
include(joinpath(@__DIR__, "common.jl"))
include(joinpath(@__DIR__, "cases.jl"))
import XCALibre.Distribute as D
using XCALibre.Driver: MissingMethodError, Region, _interrupt!

const HEAT_SOLVER = SolverSetup(solver=Cg(), preconditioner=Jacobi(), rtol=1e-8, atol=1e-12)

# conduction of cases.jl, 20 steps of 0.1 s; `every` writes VTK files
function heat(tb; transient=true, every=nothing, stop_at=nothing, iterations=20, dt=0.1, end_time=nothing)
    model, c, _ = conduction(tb; iterations=1, transient)
    config = Configuration(solvers=(T=HEAT_SOLVER,), schemes=c.schemes, boundaries=c.boundaries, initial=c.initial)
    model, config, (; stop_at, time=transient ? Transient(; dt, iterations, end_time) : Steady(; iterations, stop_when=Converged(1e-8)),
        output=every === nothing ? nothing : Output(format=VTK(), every=Iterations(every)))
end
with_boundaries(c; extra...) = Configuration(; c.algorithm, c.schemes, c.solvers, boundaries=(; c.boundaries..., extra...),
    c.initial)

rank() = is_distributed(TB) ? D.MPI.Comm_rank(TB.comm) : 0
last_rank() = is_distributed(TB) ? D.MPI.Comm_size(TB.comm) - 1 : 0
barrier() = is_distributed(TB) && D.MPI.Barrier(TB.comm)
same_everywhere(x) = !is_distributed(TB) || allequal(D.MPI.Allgather(x, TB.comm))
# one directory for every rank: STOP files and decomposed output
temperature(tb, sim) = host_cells(tb, sim.region.domain, sim[:T])
live_solvers(name) = !is_distributed(TB) ? 0 : count(h -> h.name == name, Base.get_extension(XCALibre, :XCALibrePETScExt)._handles(TB.comm))
region_fields(sim) = map(XCALibre.Testing._arrays, sim.region.fields)

# NEW SECTION: run!, step! and continuation
@testset "step! by step equals run!; a second run! continues" begin
    sim = run!(bound(heat(TB)))
    # the solves stop at rtol 1e-8
    ref = on_backend(tb -> tb === TB ? temperature(TB, sim) : temperature(tb, run!(bound(heat(tb)))); rtol=1e-6)
    @test sim.status === :max_iterations && sim.clock.step == sim.state.taken == 20 && sim.clock.time ≈ 2.0
    @test length(sim.log.T.initial_residual) == 20
    s = run_summary(sim)
    @test s.status === :max_iterations && s.iterations == 20 && haskey(s.residuals, :T)
    TB.name === :cpu || @test_throws MeshChangeError update_geometry!(sim) # device or distributed mesh
    # a static backend builds its arrays by first touch: where pages live changes, never values
    TB.name === :cpu && @test temperature(TB, run!(bound(heat(TB); backend=CPU(static=true)))) == temperature(TB, sim)

    # configured with another Δt: step!(sim; dt) sets the step
    sim = start_run!(bound(heat(TB; dt=0.05)))
    while sim.status === :running
        step!(sim; dt=0.1)
    end
    finish!(sim)
    @test sim.clock.time ≈ 2.0 && temperature(TB, sim) == ref

    sim = start_run!(bound(heat(TB)))
    step!(sim); step!(sim); finish!(sim)
    run!(sim)
    @test sim.clock.step == 20 && length(sim.log.T.initial_residual) == 20 && temperature(TB, sim) == ref
    run!(sim)
    @test sim.clock.step == 20 && sim.status === :max_iterations
    # with new limits it goes on: so many steps more, or to a time
    @test run!(sim; iterations=5).clock.step == 25 && run!(sim; end_time=2.8).clock.time ≈ 2.8

    # cases made after one do not end its solvers, on ranks PETSc's; those of dropped ones go
    first = start_run!(bound(heat(TB)))
    step!(first)
    live = map(_ -> (run!(bound(heat(TB; iterations=1))); live_solvers("T")), 1:4)
    while first.status === :running
        step!(first)
    end
    finish!(first)
    @test first.clock.step == 20 && temperature(TB, first) == ref
    @test live[4] ≤ live[2] # not one more for every case

    # a new case starts from the fields of a finished one
    model, config, kw = heat(TB)
    (; algorithm, schemes, solvers, boundaries) = config
    next = Simulation(model, Configuration(; algorithm, schemes, solvers, boundaries, initial=FromSimulation(first)); kw...)
    @test temperature(TB, next) == ref

    # or from its OpenFOAM output, every field or one; an OpenFOAM case in ASCII reads the same; a 2D run restarts
    # from its output and retraces the straight one
    cd(shared_dir(TB)) do
        output = Output(format=OpenFOAM(), every=Iterations(10))
        run!(Simulation(model, config; kw..., output))
        dir = joinpath("results", "2.00000000")
        for initial ∈ (FromFile(dir), (T=FromFile(dir),))
            @test temperature(TB, Simulation(model, Configuration(; algorithm, schemes, solvers, boundaries, initial); kw...)) == ref
        end
        @test temperature(TB, run!(Simulation(model, config; kw..., output, restart=1.0))) == ref
        if TB.name === :cpu
            ascii = mkpath("ascii")
            write(joinpath(ascii, "T"), "FoamFile\n{\n    format      ascii;\n    class       volScalarField;\n    object      T;\n}\n" *
                "internalField   nonuniform List<scalar>\n$(length(ref))\n(\n$(join(string.(ref), '\n'))\n)\n;\nboundaryField\n{\n}\n")
            @test temperature(TB, Simulation(model, Configuration(; algorithm, schemes, solvers, boundaries,
                initial=FromFile(ascii)); kw...)) == ref
            @test_throws "FromFile: " Simulation(model, Configuration(; algorithm, schemes, solvers, boundaries,
                initial=FromFile("nowhere")); kw...)
        end
    end
end

# NEW SECTION: stops
@testset "stops end every rank on the same iteration" begin
    cd(shared_dir(TB)) do
        sim = run!(bound(heat(TB; transient=false, iterations=200)))
        @test sim.status === :converged && sim.clock.step < 200 && same_everywhere(sim.clock.step)
        @test sim.log.T.initial_residual[end] <= 1e-8

        sim = run!(bound(heat(TB; stop_at=WallTime(seconds=0))))
        @test sim.status === :stopped && same_everywhere(sim.clock.step)

        sim = run!(bound(heat(TB; end_time=0.55)))
        @test sim.status === :max_iterations && sim.clock.step == 6

        sim = start_run!(bound(heat(TB)))
        step!(sim)
        rank() == 0 && touch("STOP")
        barrier()
        step!(sim)
        finish!(sim)
        barrier()
        @test sim.status === :stopped && sim.clock.step == 2 && same_everywhere(sim.clock.step) && !isfile("STOP")

        sim = start_run!(bound(heat(TB)))
        step!(sim)
        rank() == last_rank() && _interrupt!(sim)
        step!(sim)
        finish!(sim)
        @test sim.status === :interrupted && sim.clock.step == 2 && same_everywhere(sim.clock.step)

        if TB.name === :cpu
            run!(bound(heat(TB; iterations=3, every=10)))
            @test occursin("status max_iterations", read("log.txt", String)) && countlines("residuals.csv") == 4
            # WRITE writes now and leaves the schedule (every 4 steps); the final state follows
            cd(mktempdir()) do
                sim = start_run!(bound(heat(TB; iterations=6, every=4)))
                step!(sim)
                touch("WRITE")
                sim.state.last_poll = -Inf # polled at most every 2 s
                while sim.status === :running
                    step!(sim)
                end
                finish!(sim)
                @test !isfile("WRITE") && filter(endswith(".vtu"), readdir("results")) == ["time_0.2.vtu", "time_0.4.vtu", "time_0.6.vtu"]
            end
        end
    end
end

# NEW SECTION: driver contract (host only)
struct PointCloud <: AbstractDomain end
struct OtherMesh <: XCALibre.Mesh.AbstractMesh end
struct NoIterate <: AbstractAlgorithm end
XCALibre.Driver.setup(::NoIterate, state) = (;)
struct NaNAt2 <: AbstractAlgorithm end
XCALibre.Driver.setup(::NaNAt2, state) = (;)
XCALibre.Driver.iterate!(s::Bound{NaNAt2}) = nothing
XCALibre.Driver.residuals(s::Bound{NaNAt2}) = (; balance=s.region.clock.step == 2 ? NaN : 1.0)
struct Counter <: AbstractAlgorithm end
XCALibre.Driver.setup(::Counter, state) = (; n=Ref(0))
XCALibre.Driver.iterate!(s::Bound{Counter}) = (s.n[] += 1; nothing)
XCALibre.Driver.residuals(s::Bound{Counter}) = (; balance=1.0/s.n[])
struct OnePass <: AbstractAlgorithm end
XCALibre.Driver.max_outer_loops(::Type{OnePass}) = 1
XCALibre.Driver.setup(::OnePass, state) = (;)
struct Recorder
    dirs::Vector{String}
end
XCALibre.Driver.write_output!(o::Recorder, sim, run) = push!(o.dirs, pwd())

struct PrepareCount{P} <: AbstractBoundary
    patch::P
end
XCALibre.Discretise.setup(::PrepareCount, patch) = (; n=face_array(patch))
XCALibre.Discretise.prepare!(::PrepareCount, patch, data, clock) = (data.n .+= 1; nothing)
XCALibre.Discretise.boundary_law(::PrepareCount, face, data, step) = Gradient(0)
# a BC with state of its own: steps begun, kept by checkpoint_state and restore_state!
struct StepCount{P} <: AbstractBoundary
    patch::P
end
XCALibre.Discretise.setup(::StepCount, patch) = (; n=face_array(patch))
XCALibre.Discretise.boundary_law(::StepCount, face, data, step) = Gradient(0)
XCALibre.Discretise.begin_step!(bc::StepCount, clock) = (patch_data(bc).n .+= 1; nothing)
XCALibre.Driver.checkpoint_state(bc::StepCount) = copy(patch_data(bc).n)
XCALibre.Driver.restore_state!(bc::StepCount, n) = (copyto!(patch_data(bc).n, n); nothing)

if TB.name === :cpu
    @testset "domain of a region" begin
        r = Region(:main, PointCloud(), Clock(), (;), nothing)
        @test XCALibre.Driver.domain(r) === r.domain
        @test_throws NotAMeshError XCALibre.Driver.mesh(r)
        mesh = test_mesh_2d(4, 4)
        @test XCALibre.Driver.mesh(Region(:main, mesh, Clock(), (;), nothing)) === mesh
    end

    @testset "schedules: the next due iteration or time" begin
        function fired(s, steps; dt=1.0, from=0)
            c = Clock(step=from)
            d = XCALibre.Driver.due_from(s, c)
            [k for k ∈ from+1:steps if (c.step = k; c.time = k*dt; c.dt = dt; XCALibre.Driver.due!(d, c))]
        end
        @test fired(Iterations(3), 10) == [3, 6, 9] && fired(Iterations(3), 10; from=4) == [6, 9]
        @test fired(TimeInterval(0.25), 10; dt=0.1) == [3, 5, 8, 10]
        @test fired(AtIteration(4), 10) == [4] && fired(AtTime(0.3), 10; dt=0.1) == [3]
        @test_throws ArgumentError Iterations(0)
    end

    @testset "Output writes the marked fields it names, on its schedule" begin
        model, config, kw = incompressible(TB; iterations=2)
        cd(mktempdir()) do
            output = Output(format=VTK(binary=false), fields=(:p,), every=Iterations(1))
            run!(Simulation(model, config; kw..., output))
            txt = read("results/iteration_1.vtk", String)
            @test isfile("results/iteration_2.vtk") && occursin("SCALARS p", txt) && !occursin("VECTORS U", txt)
        end
    end

    @testset "the registry holds the dimensions every output field is written with" begin
        units(sim, n) = field_units(sim.region, n)
        sim = bound(incompressible(TB; iterations=1, turbulence=KOmega()))
        @test (units(sim, :U), units(sim, :p), units(sim, :phif), units(sim, :mdotf), units(sim, :k), units(sim, :nut)) ==
            (SI.velocity, SI.kinematic_pressure, SI.volume_flux, SI.mass_flux, SI.specific_energy, SI.kinematic_viscosity)
        sim = bound(compressible(TB; iterations=1))
        @test (units(sim, :p), units(sim, :mdotf), units(sim, :T), units(sim, :rho)) == (SI.pressure, SI.mass_flux, SI.temperature, SI.density)
    end

    @testset "diverged on request" begin
        log = XCALibre.Driver.RunLog{Float64}(:main, ())
        append!(XCALibre.Driver._series!(log, :p).initial_residual, [1e-3, 1e-2, 2.0])
        @test XCALibre.Driver.diverged(log, Diverged(growth=1e3, window=2))
        @test !XCALibre.Driver.diverged(log, Diverged(growth=1e4, window=2))
    end
    @testset "BC prepare! at start-up and on every outer pass" begin
        model, c, kw = incompressible(TB; iterations=3, transient=true, outer_loops=2)
        config = with_boundaries(c; probe=[PrepareCount(b.name) for b ∈ get_boundaries(model.domain.boundaries)])
        sim = run!(Simulation(model, config; kw...))
        @test all(bc -> all(==(1 + 3*2), bc.patch.data.n), sim.region.numerics.boundaries.probe)
    end

    @testset "BC begin_step! and its state through a snapshot" begin
        counted(; case_kw...) = ((model, c, kw) = incompressible(TB; transient=true, case_kw...);
            start_run!(Simulation(model, with_boundaries(c; probe=[StepCount(b.name) for b ∈ get_boundaries(model.domain.boundaries)]); kw...)))
        sim = counted(iterations=4)
        steps(sim) = unique(reduce(vcat, (Array(patch_data(bc).n) for bc ∈ sim.region.numerics.boundaries.probe)))
        step!(step!(sim))
        s = snapshot(sim)
        step!(sim)
        @test steps(sim) == [3]
        restore!(sim, s)
        @test steps(sim) == [2]
        finish!(sim)
        sim = counted(iterations=20, time_scheme=TRBDF2(), dt=Adaptive(initial=2e-4, max_courant=Inf, max_grow=5.0, tolerance=1e-7))
        while iszero(sim.algorithm.dt_control.error.rejected) && sim.clock.step < 19; step!(sim); end
        @test sim.algorithm.dt_control.error.rejected > 0 && steps(sim) == [sim.clock.step] # a step taken again begins once
        finish!(sim)
    end

    @testset "a steady run of a region in pseudo-time and one without a time derivative" begin
        solid, c = slab_regions().a
        regions = (fluid=godunov(TB; iterations=1)[1:2],
            solid=(solid, Configuration(; c.schemes, c.solvers, c.initial, boundaries=(T=[c.boundaries.T; Zerogradient(:right)],))))
        sim = run!(Simulation(; regions, time=Steady(iterations=2, stop_when=nothing), output=nothing))
        @test sim.regions.solid.scheme isa SteadyState && all(≈(400.0), sim[:solid => :T].values) && sim.clock.step == 2
    end

    @testset "algorithm contract" begin
        mesh = test_mesh_2d(4, 4)
        region(scheme=SteadyState()) = Region(:main, mesh, Clock(), (;), nothing; scheme)
        time = Steady(iterations=4)
        @test_throws MissingMethodError XCALibre.Driver.built_on(Counter)
        @test_throws ArgumentError Simulation(region(Euler()), OnePass(); time=Transient(dt=1.0, iterations=1, outer_loops=2))
        @test_throws MissingMethodError run!(Simulation(region(), NoIterate(); time))
        # how a run advances is checked at bind: each algorithm solves steady or transient cases, with the schemes it declares
        bind(algorithm; transient=true, time_scheme=nothing) = bound(incompressible(TB; iterations=1, transient, time_scheme, algorithm))
        for s ∈ (CrankNicolson(), BDF2(), TRBDF2())
            @test XCALibre.Driver.supports(PISO, s) && !XCALibre.Driver.supports(SIMPLE, s)
            @test bind(PISO(); time_scheme=s) isa Simulation
            @test_throws ArgumentError bind(SIMPLE(); time_scheme=s)
        end
        @test_throws "PISO solves no steady case: use" bind(PISO(); transient=false)
        @test_throws "SIMPLE solves no transient Euler() case: use" bind(SIMPLE())
        @test bind(PISO(); time_scheme=Euler()).clock.dt == 2e-4
        # residuals of an algorithm that solves no equation are logged and tested by Converged()
        sim = run!(Simulation(region(), Counter(); time))
        @test sim.algorithm.n[] == 4 && sim.log.balance.initial_residual == [1.0, 1/2, 1/3, 1/4]
        @test XCALibre.Driver.first_pass(sim.algorithm) && XCALibre.Driver.last_pass(sim.algorithm)
        # a non-finite residual stops the run where it first appears; the fields go to failed/
        dir = mktempdir()
        out = Recorder(String[])
        sim = run!(Simulation(region(), NaNAt2(); directory=dir, output=out,
            time=Steady(iterations=5)))
        @test sim.status === :non_finite && sim.clock.step == 2
        @test sim.log.non_finite.name === :balance && sim.log.non_finite.step == 2
        @test realpath.(out.dirs) == [realpath(joinpath(dir, "failed"))]
        @test occursin("non-finite residual of balance", read(joinpath(dir, "log.txt"), String))
    end

    @testset "schemes and solvers: `default`, an entry nothing reads, a convection no equation takes" begin
        model, config, kw = cavity_case(transient=true)
        result(schemes, solvers) = run!(Simulation(model, Configuration(; schemes, solvers, config.boundaries); kw...))
        named, common = result(config.schemes, config.solvers), result((default=Schemes(),), (default=config.solvers.U,))
        @test common[:p].values == named[:p].values
        @test_throws "`schemes.u`: nothing in this case reads it" result((; config.schemes..., u=Schemes()), config.solvers)
        @test_throws "`solvers.T`: nothing in this case reads it" result(config.schemes, (; config.solvers..., T=SolverSetup()))
        @test_throws "give `solvers.p`" result(config.schemes, (; config.solvers.U))
        @test_logs (:warn, r"`schemes.p`: `divergence` has no effect") match_mode=:any result((U=Schemes(), p=Schemes(divergence=Upwind())), config.solvers)
    end

    TB.name === :cpu && @testset "phif is the volume flux and mdotf the mass flux of every flow; an equation carries one quantity" begin
        model, config, kw = cavity_case(iterations=1)
        water = (Physics(; model.flow, material=Newtonian(nu=0.1, rho=2.5), model.domain), config, kw)
        for case ∈ (water, compressible(TB; iterations=1))
            r = run!(bound(case)).region
            phif, mdotf, rhof = (XCALibre.Simulate.lookup(r, n) for n ∈ (:phif, :mdotf, :rhof))
            @test any(!iszero, (phif[f] for f ∈ eachindex(r.domain.faces))) && all(f -> mdotf[f] ≈ rhof[f]*phif[f], eachindex(r.domain.faces))
            rho, c = XCALibre.Simulate.lookup(r, :rho), ScalarField(r.domain)
            equation(terms) = Equation(terms == 0; region=r, name=:c, bcs=(), schemes=Schemes(), solver=SolverSetup(), relaxation=nothing)
            @test all(t -> equation(t) isa Equation, (Time(rho, c) + Divergence(mdotf, c), Time(c) + Divergence(phif, c)))
            @test_throws "with a volume flux" equation(Time(rho, c) + Divergence(phif, c))
            @test_throws "with a mass flux" equation(Time(c) + Divergence(mdotf, c))
        end
    end

    @testset "p_limits hold the pressure of a compressible run" begin
        range(; p_limits...) = extrema(host_cells(TB, backend_mesh(TB, channel_mesh()), run!(bound(compressible(TB; iterations=3, algorithm=CPISO(; p_limits...))))[:p]))
        low, high = range()
        middle = (low + high)/2
        @test all(range(p_limits=(low, middle)) .≈ (low, middle))
    end

    @testset "a 2D mesh solves and logs no z component" begin
        sim = run!(bound(incompressible(TB; iterations=2, transient=true)))
        @test haskey(sim.log, :Uy) && !haskey(sim.log, :Uz)
    end

    @testset "the first iteration reads the face ν_t of the initial cells: $name" for (name, case, turbulence) ∈ (
            ("SIMPLE", incompressible, KOmega()),
            ("Godunov", godunov, KOmegaSST()))
        sim = finish!(start_run!(bound(case(TB; iterations=1, turbulence))))
        nut = Array(sim[:nut].values)[1]
        @test all(≈(nut), Array(sim[:nutf].values)[length(sim.region.domain.boundary_cellsID)+1:end])
    end

    # the face ν_t is primed at the clock time, which a time-dependent ν_t condition reads
    @testset "face ν_t primed at the clock time" begin
        model, c, kw = incompressible(TB; iterations=1, turbulence=KOmega())
        nut = [DirichletFunction(:left, (c, t, i) -> 2t), Extrapolated(:right), Dirichlet(:bottom, 0.0), Symmetry(:top)]
        sim = Simulation(model, with_boundaries(c; nut); kw...)
        bcs = sim.region.numerics.boundaries
        sim.clock.time = 1.5
        XCALibre.ModelFramework.start!(only(m for m ∈ sim.runs[1].algorithm.models if m.params isa KOmega))
        @test all(==(3.0), Array(sim[:nutf].values)[collect(patch_faces(bcs.nut[1]))])
    end

    @testset "start-up: derived! makes ν_t unless the case gives it, then ν_eff" begin
        model, c, kw = incompressible(TB; iterations=1, turbulence=KOmega())
        with_nut(nut) = Configuration(; c.algorithm, c.schemes, c.solvers, c.boundaries,
            initial=(; Base.structdiff(c.initial, (; nut=0))..., (isnothing(nut) ? (;) : (; nut))...))
        function started(cfg; rebound=false)
            sim = Simulation(model, cfg; kw...)
            rebound && rebind!(sim, sim.region.domain) # keeps what the case gave
            start_run!(sim)
            r = (host_cells(TB, sim.region.domain, sim[:nut]), maximum(Array(sim.algorithm.nueff.values)))
            finish!(sim); r
        end
        nut, nueff = started(with_nut(3.0); rebound=true)
        @test all(==(3.0), nut) && nueff ≈ 1e-5 + 3.0
        nut, nueff = started(with_nut(nothing))
        @test all(≈(K_IN/W_IN), nut) && nueff ≈ 1e-5 + K_IN/W_IN
        # per-equation petsc_options name flow and model equations
        @test Simulation(model, c; kw..., petsc_options=(all="", p="", k="", omega="")) isa Simulation
        @test_throws "no equation named P" Simulation(model, c; kw..., petsc_options=(P="",))
    end

    @testset "start-up: he from the T of initialise!" begin
        sim = initialise!(bound(compressible(TB; iterations=1)), :T, 350.0)
        start_run!(sim)
        @test all(≈(1005.0*(350.0 - 288.15)), host_cells(TB, sim.region.domain, sim[:he]))
        finish!(sim)
    end

    # NEW SECTION: mesh changes (serial host meshes only)
    quiet(f) = redirect_stdout(f, devnull)
    grid(f...) = joinpath(pkgdir(XCALibre), f...)
    geometry(m) = map(s -> copy(getfield(m, s)), (:cell_centre, :cell_volume, :cell_nsign, :face_centre, :face_normal,
        :face_e, :face_area, :face_delta, :face_weight, :face_gDiff, :face_nodes))
    function blocks()
        P, line = XCALibre.Point, XCALibre.line!
        pts = [P(0.0, 0.0, 0.0), P(1.0, 0.0, 0.0), P(0.0, 1.0, 0.0), P(1.3, 1.1, 0.0)]
        edges = [line(pts, 1, 2, 4), line(pts, 3, 4, 4), line(pts, 1, 3, 4), line(pts, 2, 4, 4)]
        patches = [XCALibre.Patch(:left, [3]), XCALibre.Patch(:right, [4]), XCALibre.Patch(:bottom, [1]), XCALibre.Patch(:top, [2])]
        quiet(() -> XCALibre.UNV2.update_mesh_format(XCALibre.generate!(XCALibre.MeshBuilder2D(pts, edges, patches,
            [XCALibre.quad(edges, [1, 2, 3, 4])])), Int64, Float64))
    end

    # compute_geometry! reproduces each reader's geometry, the mesh read at another scale, and a move and back
    @testset "compute_geometry! $name" for (name, read) ∈ (
            ("UNV2 triangles", s -> UNV2D_mesh(grid("examples/0_GRIDS/trig.unv"); scale=s)),
            ("BlockMesher", s -> s == 1 ? blocks() : nothing),
            ("UNV3 tetrahedra, faces oriented at read", s -> UNV3D_mesh(grid("examples/0_GRIDS/bfs_unv_tet_15mm.unv"); scale=s)),
            ("OpenFOAM", s -> FOAM3D_mesh(grid("test/grids/OF_graded_channel/polyMesh"); scale=s)))
        m = quiet(() -> read(1.0))
        as_read = geometry(m)
        compute_geometry!(m)
        @test isequal(geometry(m), as_read)
        points = copy(m.node_coords)
        scaled = quiet(() -> read(1.25))
        if scaled !== nothing
            m.node_coords .*= 1.25
            compute_geometry!(m)
            @test isequal(geometry(m), geometry(scaled))
        end
        dz = m isa Mesh2 ? 0.0 : 1.0
        m.node_coords .= [p + 1e-3*SVector(sin(i), cos(i), dz*sin(2i)) for (i, p) ∈ enumerate(points)]
        compute_geometry!(m)
        @test m.cell_volume != as_read[2]
        m.node_coords .= points
        compute_geometry!(m)
        @test isequal(geometry(m), as_read)
    end

    @testset "update_geometry! on any serial mesh" begin
        path = grid("examples/0_GRIDS/trig.unv")
        for m ∈ (quiet(() -> UNV2D_mesh(path; float_type=Float32)), reorder_mesh!(quiet(() -> UNV2D_mesh(path))))
            volumes = copy(m.cell_volume)
            @test update_geometry!(Region(:main, m, Clock(), (;), nothing)) isa Region
            @test m.cell_volume ≈ volumes rtol=1e-5
        end
        @test_throws MeshChangeError update_geometry!(Region(:main, OtherMesh(), Clock(), (;), nothing))
    end

    # between runs the next run starts afresh: as a new simulation from the fields after one step
    @testset "rebind! and update_geometry! between runs" begin
        flow(n) = bound(incompressible(TB; iterations=n))
        stepped() = (sim = start_run!(flow(3)); step!(sim); finish!(sim))
        sim = flow(3)
        @test_throws ArgumentError rebind!(start_run!(flow(3)), sim.region.domain)
        @test_throws MeshChangeError rebind!(flow(3), sim.region.domain)
        @test_throws MeshChangeError rebind!(sim, sim.region.domain, identity)
        fresh = let sim = flow(2), ref = stepped()
            foreach((a, b) -> copyto!(a.values, b.values), (sim[:U].x, sim[:U].y, sim[:U].z, sim[:p]),
                (ref[:U].x, ref[:U].y, ref[:U].z, ref[:p]))
            region_fields(run!(sim))[(:U, :p)]
        end
        @testset "$name" for (name, change!) ∈ (("rebind!", s -> rebind!(s, s.region.domain)), ("update_geometry!", update_geometry!))
            sim = change!(stepped())
            @test sim.status === :ready
            @test isequal(region_fields(run!(sim))[(:U, :p)], fresh)
        end
    end

    # NEW SECTION: Ctrl-C in a real process: the iteration in progress completes, the run ends :interrupted
    Sys.iswindows() || @testset "SIGINT ends the run cleanly" begin
        child = """
        using XCALibre
        model, config, kw = XCALibre.Testing.conduction_case(iterations=10^8)
        sim = start_run!(Simulation(model, config; kw...))
        step!(sim)
        touch("ready")
        try
            while sim.status === :running
                step!(sim)
            end
        catch e
            e isa InterruptException || rethrow()
            sim.status = :interrupted
        finally
            finish!(sim)
        end
        write("status", string(sim.status, " ", sim.clock.step))
        """
        cd(mktempdir()) do
            cmd = `$(Base.julia_cmd()) --project=$(dirname(Base.active_project())) --startup-file=no -e $child`
            proc = run(pipeline(cmd; stdout=devnull, stderr=devnull); wait=false)
            t0 = time()
            while !isfile("ready") && process_running(proc) && time() - t0 < 600
                sleep(0.2)
            end
            @test isfile("ready")
            sleep(1)
            kill(proc, Base.SIGINT)
            wait(proc)
            @test success(proc)
            status, step = split(read("status", String))
            @test status == "interrupted" && parse(Int, step) > 1
        end
    end
end

# NEW SECTION: units (host only: inputs are converted at bind)
using Unitful # outside the `if`: its macro must exist when the block is parsed
using XCALibre.ModelFramework: to_si, UNIT_BIND, UnitBind, warn_mixed_temperatures, with
if TB.name === :cpu

    # each kind of input: the quantity becomes its SI value; a wrong dimension is an error that names the input
    sample(x, t, i) = SVector(U_IN, 0.0, 0.0)
    unv = pkgdir(XCALibre, "examples/0_GRIDS/trig.unv")
    @testset "units: $kind" for (kind, good, si, bad, named) ∈ (
            ("scalar", () -> to_si(Newtonian(nu=15u"mm^2/s"), nothing, "the material").nu, 1.5e-5,
                () -> to_si(Newtonian(nu=1u"Pa*s"), nothing, "the material"), "the material `nu` is given in Pa s, " *
                "which is not a unit of m^2/s (a quantity per unit mass: divide by the density)"),
            ("vector", () -> to_si(Dirichlet(:left, [36, 0, 0]u"km/hr"), SI.velocity, "U").value, [10.0, 0, 0],
                () -> to_si(Dirichlet(:left, [36, 0, 0]u"km"), SI.velocity, "U"), "U `value`"),
            ("vector mixing quantities and numbers", () -> to_si(Box([0, 0, 0]u"mm", [1, 2, 3]u"mm"; inside=1u"m/s"),
                SI.velocity, "U").shape.hi, [1e-3, 2e-3, 3e-3], () -> to_si(Dirichlet(:left, [1u"m/s", 0, 0]), SI.velocity, "U"),
                "U `value` mixes quantities and bare numbers"),
            ("function", () -> to_si(DirichletFunction(:left, sample), SI.velocity, "U").value, sample,
                () -> to_si(DirichletFunction(:left, (x, t, i) -> SVector(1, 0, 0)u"m/s"), SI.velocity, "U"),
                "U `value` is a function that returns quantities"),
            ("temperature", () -> to_si(SensibleEnthalpy(Tref=25u"°C"), nothing, "the energy").Tref, 298.15,
                () -> to_si(Dirichlet(:left, 1u"W"), SI.specific_energy, "he"), "he `value`"),
            ("temperature difference", () -> to_si(Sutherland(mu_ref=1u"Pa*s", T_ref=0u"°C", S=110u"K"), nothing, "mu").T_ref,
                273.15, () -> to_si(Sutherland(mu_ref=1u"Pa*s", T_ref=0u"°C", S=110u"°C"), nothing, "mu"),
                "mu `S` is a difference"),
            ("Robin, the units of `a` shared", () -> to_si(Robin(:left; a=10u"W/m^2/K", b=50u"W/m/K",
                value=3u"kW/m^2"), SI.temperature, "T").value.value, 3000.0, () -> to_si(Robin(:left; a=10u"W/m^2/K",
                b=50u"W/m^2/K", value=3u"kW/m^2"), SI.temperature, "T"), "T `value` `b` is given in"),
            ("mesh unit", () -> UNV2D_mesh(unv; unit=u"mm").node_coords, UNV2D_mesh(unv; scale=0.001).node_coords,
                () -> UNV2D_mesh(unv; unit=u"s"), "not a length"))
        @test good() == si
        @test_throws named bad()
    end

    @testset "units: labels name N and Pa, else base units as a fraction; forces(...; units=true) are quantities" begin
        @test string.((SI.force, SI.pressure, SI.kinematic_viscosity, SI.dynamic_viscosity, SI.density, SI.dimensionless)) ==
            ("N", "Pa", "m^2/s", "kg/(m*s)", "kg/m^3", "-")
        sim = cd(() -> run!(bound(incompressible(TB; iterations=1))), mktempdir())
        F, Fq = forces(sim, :bottom), forces(sim, :bottom; units=true)
        @test unit(Fq.viscous[1]) == u"N" && unit(Fq.moment[1]) == u"N*m" && ustrip.(Fq.viscous) == F.viscous &&
            ustrip.(Fq.moment) == F.moment && Fq.time == F.time
    end

    @testset "units: strict refuses a bare number, absolute temperatures warn when mixed" begin
        with(UNIT_BIND => UnitBind(true)) do
            @test to_si(0, SI.velocity, "U") == 0
            @test_throws "strict_units: give T with units" to_si(0, SI.temperature, "T")
        end
        @test_logs (:warn, r"bare ones are read as K: b") with(UNIT_BIND => UnitBind()) do
            to_si(300u"K", SI.temperature, "a"), to_si(300, SI.temperature, "b")
            warn_mixed_temperatures()
        end
    end

    # the same case given with units and in bare SI numbers; strict_units refuses the bare one
    @testset "units: a case with and without units is the same" begin
        _, config, _ = incompressible(TB; iterations=2, transient=true)
        (; schemes) = config
        # unit values whose SI value is exactly the bare one
        function channel(units; kw...)
            v(quantity, bare) = units ? quantity : bare
            physics = Physics(flow=Incompressible(), material=Newtonian(nu=v(10u"mm^2/s", 1e-5)),
                domain=backend_mesh(TB, channel_mesh()))
            boundaries = (U=[Dirichlet(:left, v([50, 0, 0]u"cm/s", [0.5, 0, 0])), Extrapolated(:right), Wall(:bottom),
                    Symmetry(:top)], p=[Extrapolated(:left), Dirichlet(:right, v(0u"m^2/s^2", 0)), Wall(:bottom), Symmetry(:top)])
            initial = (U=Box(v([0, 0, 0]u"mm", [0, 0, 0]), v([30, 20, 1]u"mm", [0.03, 0.02, 0.001]);
                inside=v([20, 0, 0]u"cm/s", [0.2, 0, 0])),)
            sim = Simulation(physics, Configuration(; schemes, config.solvers, boundaries, initial);
                time=Transient(dt=v(0.2u"ms", 2e-4), iterations=2), output=nothing, kw...)
            cd(() -> run!(sim), mktempdir())
        end
        a, b = channel(true; strict_units=true), channel(false)
        @test all(n -> host_cells(TB, a.region.domain, a[n]) == host_cells(TB, b.region.domain, b[n]), (:U, :p))
        @test_throws "strict_units: give `time` `dt` with units" channel(false; strict_units=true)
    end
end

# NEW SECTION: 0.7 forms (host only)
if TB.name === :cpu
    @testset "each removed 0.7 form names its replacement" begin
        for (name, (old, new)) ∈ pairs(XCALibre.REMOVED_08)
            f = getfield(XCALibre, name)
            call = f isa UnionAll ? () -> f{Nothing}() : () -> f()
            @test_throws XCALibre.Removed08(old, new) call()
        end
        model, config, kw = cavity_case()
        @test_throws XCALibre.Removed08 run!(model, config)
        @test_throws "give `flow` and `material`" Physics(; fluid=nothing, domain=model.domain)
        @test_throws "Simulation(model, config; time" Configuration(; config.schemes, config.solvers, config.boundaries, runtime=1)
        @test_throws "Transient(scheme; dt, end_time)" Physics(; time=1, domain=model.domain)
        @test_throws "stop_when=Converged(1e-7)" SolverSetup(convergence=1e-7)
        @test_throws "adapt(backend, mesh)" Configuration(; config.schemes, config.solvers, config.boundaries, hardware=:cpu)
        @test_throws "give how the case advances" Simulation(model, config)
        @test_throws "monitors=" Configuration(; config.schemes, config.solvers, config.boundaries, postprocess=())
        @test_throws "`cAlpha` to `VOFPISO`" VOF(sigma=0.07, cAlpha=1.0, gravity=[0, -9.81, 0])
        @test_throws XCALibre.Removed08 Probe(:U, model.domain; location=[0.5, 0.5, 0.0], name="p")
        @test_throws XCALibre.Removed08 FieldAverage(VectorField(model.domain))
        @test_throws XCALibre.Removed08 Schemes(laplacian=Linear())
        @test_throws XCALibre.Removed08 Schemes(limiter=nothing)
        @test_throws XCALibre.Removed08 SIMPLE_MRF()
        @test_throws "give `max_courant=...`" LocalTimeStepping(maxCo=0.5)
        turned(axis) = [Periodic(:left, :right; axis), Wall(:bottom), Wall(:top)]
        @test_throws "with different axes" Simulation(model, Configuration(; config.schemes, config.solvers,
            boundaries=(U=turned((0, 0, 1)), p=turned((0, 0, -1)))); kw...)
        @test_throws "a rotating zone is a cell group" RotatingZone(:fan; omega=1, axis=(0, 0, 1), radius_outer=0.1)
    end
end

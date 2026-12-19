# Driver: step!/run! equivalence, step!(sim; dt), continuation and stops (every rank on one iteration) on every backend;
# run!(model, config) twice and re-initialised fields (CPU, MPI); region, divergence, contract, log
# files, WRITE, schedules, mesh changes and SIGINT on the CPU. Fingerprints check continuation for every cell.
include(joinpath(@__DIR__, "common.jl"))
include(joinpath(@__DIR__, "cases.jl"))
import XCALibre.Distribute as D
using XCALibre.Driver: MissingMethodError, Region, _interrupt!

const HEAT_SOLVER = SolverSetup(solver=Cg(), preconditioner=Jacobi(), convergence=1e-8, relax=1.0, rtol=1e-8, atol=1e-12)

# conduction of cases.jl, 20 steps of 0.1 s unless runtime says otherwise
function heat(tb; transient=true, runtime...)
    model, c, _ = conduction(tb; iterations=1, transient)
    # a new Configuration: its constructor moves the runtime to the device
    model, Configuration(solvers=HEAT_SOLVER, schemes=c.schemes, hardware=c.hardware, boundaries=c.boundaries,
        runtime=Runtime(; iterations=20, write_interval=-1, time_step=transient ? 0.1 : 1, runtime...))
end

rank() = is_distributed(TB) ? D.MPI.Comm_rank(TB.comm) : 0
last_rank() = is_distributed(TB) ? D.MPI.Comm_size(TB.comm) - 1 : 0
barrier() = is_distributed(TB) && D.MPI.Barrier(TB.comm)
same_everywhere(x) = !is_distributed(TB) || allequal(D.MPI.Allgather(x, TB.comm))
# one directory for every rank: STOP files and decomposed output
shared_dir() = is_distributed(TB) ? D.MPI.bcast(rank() == 0 ? mktempdir() : "", TB.comm; root=0) : mktempdir()
temperature(tb, model) = host_cells(tb, model.domain, model.energy.T)
flow_state(model) = (host_cells(TB, model.domain, model.momentum.U), gather_cells(TB, model.domain, model.momentum.p.values))
region_fields(sim) = map(XCALibre.Testing._arrays, sim.region.fields)

# NEW SECTION: run!, step! and continuation
@testset "step! by step equals run!; a second run! continues" begin
    model, config = heat(TB)
    sim = run!(Simulation(model, config))
    # the solves stop at rtol 1e-8
    ref = on_backend(tb -> tb === TB ? temperature(TB, model) : (mc = heat(tb); run!(Simulation(mc...)); temperature(tb, mc[1]));
        rtol=1e-6)
    @test sim.status === :max_iterations && sim.clock.step == sim.clock.taken == 20 && sim.clock.time ≈ 2.0
    @test length(sim.log.T.initial_residual) == 20 && sim[:T] === model.energy.T
    s = run_summary(sim)
    @test s.status === :max_iterations && s.iterations == 20 && haskey(s.residuals, :T)
    TB.name === :cpu || @test_throws MeshChangeError update_geometry!(sim) # device or distributed mesh

    # configured with another Δt: step!(sim; dt) sets the step
    model, config = heat(TB; time_step=0.05)
    sim = start_run!(Simulation(model, config))
    while sim.status === :running
        step!(sim; dt=0.1)
    end
    finish!(sim)
    @test sim.clock.time ≈ 2.0 && temperature(TB, model) == ref

    model, config = heat(TB)
    sim = start_run!(Simulation(model, config))
    step!(sim); step!(sim); finish!(sim)
    run!(sim)
    @test sim.clock.step == 20 && length(sim.log.T.initial_residual) == 20 && temperature(TB, model) == ref
    run!(sim)
    @test sim.clock.step == 20 && sim.status === :max_iterations
end

# the face flux stays on the model between run!(model, config) calls; on MPI this is psimple's continuation
if TB.name !== :cuda
    @testset "run!(model, config) twice retraces one run; re-initialised fields start afresh" begin
        n = 4
        m1, c1, _ = incompressible(TB; iterations=2n)
        r1 = run!(m1, c1; progress=false)
        m2, c2, _ = incompressible(TB; iterations=n)
        run!(m2, c2; progress=false)
        r2 = run!(m2, c2; progress=false)
        @test flow_state(m2) == flow_state(m1)
        @test all(isequal(r1[k][n+1:2n], r2[k]) for k ∈ keys(r2))
        m3, c3, _ = incompressible(TB; iterations=n)
        r3 = run!(m3, c3; progress=false)
        initialise!(m2.momentum.U, [U_IN, 0.0, 0.0])
        initialise!(m2.momentum.p, 0.0)
        r4 = run!(m2, c2; progress=false)
        @test flow_state(m2) == flow_state(m3) && isequal(r3, r4)
    end
end

# NEW SECTION: stops
@testset "stops end every rank on the same iteration" begin
    cd(shared_dir()) do
        sim = run!(Simulation(heat(TB; transient=false, iterations=200)...))
        @test sim.status === :converged && sim.clock.step < 200 && same_everywhere(sim.clock.step)
        @test sim.log.T.initial_residual[end] <= sim.log.T.tolerance

        sim = run!(Simulation(heat(TB; stop_at=WallTime(seconds=0))...))
        @test sim.status === :stopped && same_everywhere(sim.clock.step)

        sim = run!(Simulation(heat(TB; end_time=0.55)...))
        @test sim.status === :max_iterations && sim.clock.step == 6

        sim = start_run!(Simulation(heat(TB)...))
        step!(sim)
        rank() == 0 && touch("STOP")
        barrier()
        step!(sim)
        finish!(sim)
        barrier()
        @test sim.status === :stopped && sim.clock.step == 2 && same_everywhere(sim.clock.step) && !isfile("STOP")

        sim = start_run!(Simulation(heat(TB)...))
        step!(sim)
        rank() == last_rank() && _interrupt!(sim)
        step!(sim)
        finish!(sim)
        @test sim.status === :interrupted && sim.clock.step == 2 && same_everywhere(sim.clock.step)

        if TB.name === :cpu
            run!(Simulation(heat(TB; iterations=3, write_interval=10)...; output=VTK()))
            @test occursin("status max_iterations", read("log.txt", String)) && countlines("residuals.csv") == 4
            # WRITE writes now and leaves the schedule (every 4 steps); the final state follows
            cd(mktempdir()) do
                sim = start_run!(Simulation(heat(TB; iterations=6, write_interval=4)...; output=VTK()))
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
XCALibre.Driver.write_output!(o::Recorder, sim) = push!(o.dirs, pwd())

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
        model, config, _ = incompressible(TB; iterations=2)
        region = Region(:main, model.domain, Clock(), (;), config, model)
        XCALibre.Simulate.output!(region, :U, model.momentum.U)
        XCALibre.Simulate.output!(region, :p, model.momentum.p)
        cd(mktempdir()) do
            output = XCALibre.Driver.Output(format=VTK(binary=false), fields=(:p,), every=Iterations(1))
            run!(Simulation(region, SIMPLE(); runtime=config.runtime, output))
            txt = read("results/iteration_1.vtk", String)
            @test isfile("results/iteration_2.vtk") && occursin("SCALARS p", txt) && !occursin("VECTORS U", txt)
        end
        # polar SIMPLE_MRF output replaces the marked fields, as before 0.7.4
        model, config, kw = mrf(TB; iterations=1)
        sim = Simulation(model, config; kw...)
        extra = [sim.region.output; :k => model.momentum.p]
        @test first.(XCALibre.Driver.output_fields(sim.algorithm, extra)) == [:U, :Up, :p, :mask]
    end

    @testset "the registry holds the dimensions every output field is written with" begin
        units(sim, n) = field_units(sim.region, n)
        model, config, _ = incompressible(TB; iterations=1, turbulence=RANS{KOmega}())
        sim = Simulation(model, config)
        @test (units(sim, :U), units(sim, :p), units(sim, :mdotf), units(sim, :k), units(sim, :nut)) ==
            (SI.velocity, SI.kinematic_pressure, SI.volume_flux, SI.specific_energy, SI.kinematic_viscosity)
        model, config, _ = compressible(TB; iterations=1)
        sim = Simulation(model, config)
        @test (units(sim, :p), units(sim, :mdotf), units(sim, :T), units(sim, :rho)) == (SI.pressure, SI.mass_flux, SI.temperature, SI.density)
    end

    @testset "diverged on request" begin
        log = XCALibre.Driver.RunLog{Float64}(())
        append!(XCALibre.Driver._series!(log, :p, 1e-6).initial_residual, [1e-3, 1e-2, 2.0])
        @test XCALibre.Driver.diverged(log, Diverged(growth=1e3, window=2))
        @test !XCALibre.Driver.diverged(log, Diverged(growth=1e4, window=2))
    end
    @testset "BC prepare! at start-up and on every outer pass" begin
        model, c, _ = incompressible(TB; iterations=3, transient=true)
        probe = assign(region=model.domain, (probe=[PrepareCount(b.name) for b ∈ get_boundaries(model.domain.boundaries)],))
        config = Configuration(solvers=c.solvers, schemes=c.schemes, runtime=c.runtime, hardware=c.hardware,
            boundaries=merge(c.boundaries, probe))
        sim = run!(Simulation(model, config; outer_loops=2))
        @test all(bc -> all(==(1 + 3*2), bc.patch.data.n), sim.region.numerics.boundaries.probe)
    end

    @testset "BC begin_step! and its state through a snapshot" begin
        model, c, _ = incompressible(TB; iterations=4, transient=true)
        probe = assign(region=model.domain, (probe=[StepCount(b.name) for b ∈ get_boundaries(model.domain.boundaries)],))
        config = Configuration(solvers=c.solvers, schemes=c.schemes, runtime=c.runtime, hardware=c.hardware,
            boundaries=merge(c.boundaries, probe))
        sim = start_run!(Simulation(model, config))
        steps() = unique(reduce(vcat, (Array(patch_data(bc).n) for bc ∈ sim.region.numerics.boundaries.probe)))
        step!(step!(sim))
        s = snapshot(sim)
        step!(sim)
        @test steps() == [3]
        restore!(sim, s)
        @test steps() == [2]
        finish!(sim)
    end

    @testset "algorithm contract" begin
        mesh = test_mesh_2d(4, 4)
        region() = Region(:main, mesh, Clock(), (;), nothing)
        runtime = Runtime(iterations=4, write_interval=-1, time_step=1)
        @test_throws MissingMethodError XCALibre.Driver.built_on(Counter)
        @test_throws ArgumentError Simulation(region(), OnePass(); runtime, outer_loops=2)
        @test_throws MissingMethodError run!(Simulation(region(), NoIterate(); runtime))
        # a built-in algorithm binds from a region with no options
        model, config, _ = incompressible(TB; iterations=1)
        @test Simulation(Region(:main, model.domain, Clock(), (;), config, model), SIMPLE(); runtime=config.runtime) isa Simulation
        # time schemes checked at bind: Crank-Nicolson and BDF2 only where the algorithm declares them; a steady run takes
        # SteadyState only
        bind(A; transient=true) = Simulation(Region(:main, model.domain, Clock(), (;), config, model), A; runtime=config.runtime, transient)
        for s ∈ (CrankNicolson, BDF2)
            model, config, _ = incompressible(TB; iterations=1, transient=true, time_scheme=s)
            @test XCALibre.Driver.supports(PISO, s()) && !XCALibre.Driver.supports(SIMPLE, s())
            @test bind(PISO()) isa Simulation
            @test_throws ArgumentError bind(SIMPLE())
            @test_throws ArgumentError bind(PISO(); transient=false)
        end
        model, config, _ = incompressible(TB; iterations=1, transient=true, time_scheme=Euler)
        @test bind(PISO()).clock.dt == config.runtime.dt[1] # a clock made without a step takes the runtime's
        @test_throws ArgumentError bind(SIMPLE(); transient=false)
        # residuals of an algorithm that solves no equation are logged and tested by Converged()
        sim = run!(Simulation(region(), Counter(); runtime))
        @test sim.algorithm.n[] == 4 && sim.log.balance.initial_residual == [1.0, 1/2, 1/3, 1/4]
        @test XCALibre.Driver.first_pass(sim.algorithm) && XCALibre.Driver.last_pass(sim.algorithm)
        # a non-finite residual stops the run where it first appears; the fields go to failed/
        dir = mktempdir()
        out = Recorder(String[])
        sim = run!(Simulation(region(), NaNAt2(); directory=dir, output=out,
            runtime=Runtime(iterations=5, write_interval=10, time_step=1)))
        @test sim.status === :non_finite && sim.clock.step == 2
        @test sim.log.non_finite.name === :balance && sim.log.non_finite.step == 2
        @test realpath.(out.dirs) == [realpath(joinpath(dir, "failed"))]
        @test occursin("non-finite residual of balance", read(joinpath(dir, "log.txt"), String))
    end

    @testset "a 2D mesh solves and logs no z component; run!(model, config) keeps today's zero" begin
        model, config, _ = incompressible(TB; iterations=2, transient=true)
        sim = run!(Simulation(model, config))
        @test haskey(sim.log, :Uy) && !haskey(sim.log, :Uz)
        model, config, _ = incompressible(TB; iterations=2, transient=true)
        @test run!(model, config; progress=false).Uz == zeros(2)
    end

    @testset "the first iteration reads the face ν_t of the initial cells: $name" for (name, case, turbulence, kw) ∈ (
            ("SIMPLE", incompressible, RANS{KOmega}(), (;)),
            ("godunov!", godunov, RANS{KOmegaSST}(walls=(:bottom,)), (;)))
        model, config, _ = case(TB; iterations=1, turbulence)
        finish!(start_run!(Simulation(model, config; kw...)))
        nut = model.turbulence.nut.values[1]
        @test all(≈(nut), model.turbulence.nutf.values[length(model.domain.boundary_cellsID)+1:end])
    end

    # the face ν_t is primed at the clock time, which a time-dependent ν_t condition reads
    @testset "face ν_t primed at the clock time" begin
        model, config, _ = incompressible(TB; iterations=1, turbulence=RANS{KOmega}())
        nut = [DirichletFunction(:left, (c, t, i) -> 2t), Extrapolated(:right), Dirichlet(:bottom, 0.0), Symmetry(:top)]
        bcs = assign(region=model.domain, (; nut))
        XCALibre.Solvers.prime_face_nut!(model, bcs, 1.5, config)
        @test all(==(3.0), Array(model.turbulence.nutf.values)[collect(patch_faces(bcs.nut[1]))])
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
        flow(n) = incompressible(TB; iterations=n)[1:2]
        stepped() = (sim = start_run!(Simulation(flow(3)...)); step!(sim); finish!(sim))
        @test_throws ArgumentError rebind!(start_run!(Simulation(flow(3)...)), flow(3)[1].domain)
        @test_throws MeshChangeError rebind!(Simulation(flow(3)...), flow(3)[1].domain)
        sim = Simulation(flow(3)...)
        @test_throws MeshChangeError rebind!(sim, sim.region.domain, identity)
        fresh = let (model, config) = flow(2), ref = stepped()
            foreach((a, b) -> copyto!(a.values, b.values), (model.momentum.U.x, model.momentum.U.y, model.momentum.U.z,
                model.momentum.p), (ref[:U].x, ref[:U].y, ref[:U].z, ref[:p]))
            region_fields(run!(Simulation(model, config)))[(:U, :p)]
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
        model, config = XCALibre.Testing.conduction_case(iterations=10^8)
        sim = start_run!(Simulation(model, config))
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
                "which is not a unit of m^2*s^-1 (a quantity per unit mass: divide by the density)"),
            ("vector", () -> to_si(Dirichlet(:left, [36, 0, 0]u"km/hr"), SI.velocity, "U").value, [10.0, 0, 0],
                () -> to_si(Dirichlet(:left, [36, 0, 0]u"km"), SI.velocity, "U"), "U `value`"),
            ("vector mixing quantities and numbers", () -> to_si(Box([0, 0, 0]u"mm", [1, 2, 3]u"mm"; inside=1u"m/s"),
                SI.velocity, "U").hi, [1e-3, 2e-3, 3e-3], () -> to_si(Dirichlet(:left, [1u"m/s", 0, 0]), SI.velocity, "U"),
                "U `value` mixes quantities and bare numbers"),
            ("function", () -> to_si(DirichletFunction(:left, sample), SI.velocity, "U").value, sample,
                () -> to_si(DirichletFunction(:left, (x, t, i) -> SVector(1, 0, 0)u"m/s"), SI.velocity, "U"),
                "U `value` is a function that returns quantities"),
            ("temperature", () -> to_si(SensibleEnthalpy(Tref=25u"°C"), nothing, "the energy").Tref, 298.15,
                () -> to_si(FixedTemperature(:left, 1u"W"), SI.specific_energy, "he"), "he `value`"),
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
        schemes = map(s -> Schemes(SteadyState(), s.divergence, s.laplacian, s.gradient, s.limiter), config.schemes)
        # unit values whose SI value is exactly the bare one
        function channel(units; kw...)
            v(quantity, bare) = units ? quantity : bare
            physics = Physics(time=Transient(), flow=Incompressible(), material=Newtonian(nu=v(10u"mm^2/s", 1e-5)),
                domain=backend_mesh(TB, channel_mesh()))
            boundaries = (U=[Dirichlet(:left, v([50, 0, 0]u"cm/s", [0.5, 0, 0])), Extrapolated(:right), Wall(:bottom),
                    Symmetry(:top)], p=[Extrapolated(:left), Dirichlet(:right, v(0u"m^2/s^2", 0)), Wall(:bottom), Symmetry(:top)])
            initial = (U=Box(v([0, 0, 0]u"mm", [0, 0, 0]), v([30, 20, 1]u"mm", [0.03, 0.02, 0.001]);
                inside=v([20, 0, 0]u"cm/s", [0.2, 0, 0])),)
            sim = Simulation(physics, Configuration(; schemes, config.solvers, boundaries, initial);
                runtime=Runtime(iterations=2, dt=v(0.2u"ms", 2e-4)), output=nothing, kw...)
            cd(() -> run!(sim), mktempdir())
        end
        a, b = channel(true; strict_units=true), channel(false)
        @test all(n -> host_cells(TB, a.region.domain, a[n]) == host_cells(TB, b.region.domain, b[n]), (:U, :p))
        @test_throws "strict_units: give the material `nu` with units" channel(false; strict_units=true)
    end
end

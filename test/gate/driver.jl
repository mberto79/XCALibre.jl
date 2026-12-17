# Driver: step!/run! equivalence, step!(sim; dt), continuation and stops (every rank on one iteration) on every backend;
# run!(model, config) twice and re-initialised fields (CPU, MPI); restart (MPI); region, divergence, contract, log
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
                @test !isfile("WRITE") && filter(endswith(".vtk"), readdir()) == ["time_2.vtk", "time_4.vtk", "time_6.vtk"]
            end
        end
    end
end

# NEW SECTION: restart from decomposed output (distributed, 3D only)
# resumed at K, the run retraces the straight run's last K steps: the time path (PISO) and turbulence fields (SST);
# the resumed run never ran steps 1:K
const BOX = test_mesh_3d(6, 3, 3; lengths=(0.06, 0.02, 0.02), jitter=0.1)
const BOX_WALLS = (:bottom, :top, :back, :front)

function restart_case(; transient, sst, iterations, write_interval)
    m = backend_mesh(TB, BOX)
    model = Physics(time=transient ? Transient() : Steady(), fluid=Fluid{Incompressible}(nu=1e-5),
        turbulence=sst ? RANS{KOmegaSST}(walls=BOX_WALLS) : RANS{Laminar}(), energy=Energy{Isothermal}(), domain=m)
    walls(v) = [Dirichlet(w, v) for w ∈ BOX_WALLS]
    bcs = (U=[Dirichlet(:left, [U_IN, 0.0, 0.0]), Extrapolated(:right), [Wall(w, [0.0, 0.0, 0.0]) for w ∈ BOX_WALLS]...],
        p=[Extrapolated(:left), Dirichlet(:right, 0.0), [Wall(w) for w ∈ BOX_WALLS]...])
    r, ts = transient ? (1.0, Euler) : (0.7, SteadyState)
    solvers, schemes = (U=tight(Bicgstab(), r), p=tight(Cg(), transient ? 1.0 : 0.3)), (U=Schemes(time=ts, divergence=Upwind), p=Schemes())
    if sst
        bcs = (; bcs..., k=[Dirichlet(:left, K_IN), Zerogradient(:right), walls(1e-12)...],
            omega=[Dirichlet(:left, W_IN), Zerogradient(:right), walls(W_IN)...],
            nut=[Dirichlet(:left, K_IN/W_IN), Extrapolated(:right), walls(0.0)...])
        solvers = (; solvers..., k=tight(Bicgstab(), 0.6), omega=tight(Bicgstab(), 0.6), y=tight(Cg(), 1.0))
        schemes = (; schemes..., k=Schemes(divergence=Upwind), omega=Schemes(divergence=Upwind), y=Schemes())
    end
    config = Configuration(; solvers, schemes, hardware=backend_hardware(TB), boundaries=assign(region=m, bcs),
        runtime=Runtime(; iterations, write_interval, time_step=transient ? 2e-4 : 1))
    initialise!(model.momentum.U, [U_IN, 0.0, 0.0])
    initialise!(model.momentum.p, 0.0)
    if sst
        initialise!(model.turbulence.k, K_IN)
        initialise!(model.turbulence.omega, W_IN)
        initialise!(model.turbulence.nut, K_IN/W_IN)
    end
    model, config
end

if TB.name === :mpi
    @testset "restart retraces the straight run: $name" for (name, transient, sst) ∈ (("PISO", true, false),
            ("SIMPLE k-omega SST", false, true))
        K, N = 4, 8
        cd(shared_dir()) do
            straight = run!(Simulation(restart_case(; transient, sst, iterations=N, write_interval=K)...; output=OpenFOAM()))
            resumed = run!(Simulation(restart_case(; transient, sst, iterations=N, write_interval=-1)...;
                restart=transient ? round(K*2e-4; digits=8) : K))
            @test resumed.clock.step == N && resumed.log.p.step == K+1:N
            @test resumed.log.p.initial_residual == straight.log.p.initial_residual[K+1:N]
            # the stored previous-run flux (mdotf, Umdot, pmdot) is a reuse cache, filled by the restart only
            solution(sim) = Base.structdiff(region_fields(sim), NamedTuple{(:mdotf, :Umdot, :pmdot)})
            @test isequal(solution(resumed), solution(straight))
            @test resumed.algorithm.mdotf.values == straight.algorithm.mdotf.values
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
            output = XCALibre.Driver.Output(fields=(:p,), every=Iterations(1))
            run!(Simulation(region, SIMPLE(); runtime=config.runtime, output))
            txt = read("iteration_1.vtk", String)
            @test isfile("iteration_2.vtk") && occursin("SCALARS p", txt) && !occursin("VECTORS U", txt)
        end
        # polar SIMPLE_MRF output replaces the marked fields, as before 0.7.4
        model, config, kw = mrf(TB; iterations=1)
        sim = Simulation(model, config; kw...)
        extra = [sim.region.output; :k => model.momentum.p]
        @test first.(XCALibre.Driver.output_fields(sim.algorithm, extra)) == [:U, :Up, :p, :mask]
    end

    @testset "diverged on request" begin
        log = XCALibre.Driver.RunLog{Float64}(())
        append!(XCALibre.Driver._series!(log, :p, 1e-6).initial_residual, [1e-3, 1e-2, 2.0])
        @test XCALibre.Driver.diverged(log, Diverged(growth=1e3, window=2))
        @test !XCALibre.Driver.diverged(log, Diverged(growth=1e4, window=2))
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
            ("SIMPLE without the transpose stress", incompressible, RANS{KOmega}(), (; transpose_stress=false)),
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
        @test all(==(3.0), Array(model.turbulence.nutf.values)[collect(bcs.nut[1].IDs_range)])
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

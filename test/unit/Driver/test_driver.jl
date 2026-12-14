# Driver: Simulation, run!/start_run!/step!/finish!, stops, status, log and the algorithm contract
using XCALibre.Driver: MissingMethodError, Region, _interrupt!

struct PointCloud <: AbstractDomain end

const DRIVER_MESH = UNV2D_mesh(joinpath(pkgdir(XCALibre, "examples/0_GRIDS"), "laplace_2d_mesh.unv"))

function driver_case(; time=Transient(), runtime_kw...)
    mesh = DRIVER_MESH
    model = Physics(time=time, solid=Solid{Uniform}(k=10.0), energy=Energy{Conduction}(), domain=mesh)
    bcs = assign(region=mesh, (T=[Dirichlet(:left_wall, 10.0), Zerogradient(:right_wall),
        Dirichlet(:bottom_wall, 20.0), Zerogradient(:upper_wall)],))
    solvers = SolverSetup(solver=Cg(), preconditioner=Jacobi(), convergence=1e-8, relax=1.0, rtol=1e-4, atol=1e-10)
    schemes = Schemes(time=time isa Steady ? SteadyState : Euler, laplacian=Linear)
    runtime = Runtime(; iterations=20, write_interval=-1, time_step=time isa Steady ? 1 : 0.1, runtime_kw...)
    model, Configuration(solvers=solvers, schemes=schemes, runtime=runtime,
        hardware=Hardware(backend=CPU(), workgroup=1024), boundaries=bcs)
end

@testset "domain of a region" begin
    r = Region(:main, PointCloud(), Clock(), (;), nothing)
    @test XCALibre.Driver.domain(r) === r.domain
    @test_throws NotAMeshError XCALibre.Driver.mesh(r)
    @test XCALibre.Driver.mesh(Region(:main, DRIVER_MESH, Clock(), (;), nothing)) === DRIVER_MESH
end

@testset "step by step equals run!" begin
    model, config = driver_case()
    sim = run!(Simulation(model, config))
    T_run = copy(model.energy.T.values)
    @test sim.status == :max_iterations && sim.clock.step == 20
    @test length(sim.log.T.initial_residual) == 20 && sim[:T] === model.energy.T

    model, config = driver_case()
    sim = Simulation(model, config)
    @test sim.status == :ready
    start_run!(sim)
    while sim.status == :running
        step!(sim)
    end
    finish!(sim)
    @test model.energy.T.values == T_run
    @test sim.clock.time ≈ 2.0 && sim.clock.taken == 20
    s = run_summary(sim)
    @test s.status == :max_iterations && s.iterations == 20 && haskey(s.residuals, :T)
end

_with_dt(c, dt) = Configuration(solvers=c.solvers, schemes=c.schemes, hardware=c.hardware,
    boundaries=c.boundaries, runtime=Runtime(iterations=3, write_interval=-1, time_step=dt))

@testset "step!(sim; dt) sets the time step" begin
    cases = (T=() -> XCALibre.Testing.conduction_case(),
        U=() -> XCALibre.Testing.cavity_case(transient=true))
    for (name, case) in pairs(cases)
        _field(m) = name == :T ? m.energy.T.values : m.momentum.U.x.values
        model, config = case()
        run!(Simulation(model, config))
        ref = copy(_field(model))
        model, config = case()
        sim = Simulation(model, _with_dt(config, 0.05))
        start_run!(sim)
        foreach(_ -> step!(sim; dt=config.runtime.dt[1]), 1:3)
        finish!(sim)
        @test sim.clock.time ≈ 3config.runtime.dt[1] && _field(model) == ref
    end
end

@testset "a second run! continues" begin
    cases = (
        HeatConduction=() -> driver_case(iterations=3),
        SIMPLE=() -> XCALibre.Testing.cavity_case(iterations=3),
        PISO=() -> XCALibre.Testing.cavity_case(transient=true, iterations=3))
    for (name, case) in pairs(cases)
        _fields(m) = name == :HeatConduction ? (copy(m.energy.T.values),) :
            (copy(m.momentum.U.x.values), copy(m.momentum.p.values))
        key = name == :HeatConduction ? :T : :p
        model, config = case()
        run!(Simulation(model, config))
        ref = _fields(model)
        model, config = case()
        sim = Simulation(model, config)
        start_run!(sim); step!(sim); step!(sim); finish!(sim)
        run!(sim)
        @test sim.clock.step == 3 && length(getproperty(sim.log, key).initial_residual) == 3
        @test _fields(model) == ref
        run!(sim)
        @test sim.clock.step == 3 && sim.status == :max_iterations
    end
end

@testset "stops" begin
    dir = mktempdir()
    cd(dir) do
        # a steady run stops when every residual is below its tolerance
        model, config = driver_case(time=Steady(), iterations=200)
        sim = run!(Simulation(model, config))
        @test sim.status == :converged && sim.clock.step < 200
        @test sim.log.T.initial_residual[end] <= sim.log.T.tolerance

        model, config = driver_case(stop_at=WallTime(seconds=0))
        @test run!(Simulation(model, config)).status == :stopped

        model, config = driver_case()
        touch("STOP")
        sim = run!(Simulation(model, config))
        @test sim.status == :stopped && sim.clock.step == 1 && !isfile("STOP")

        model, config = driver_case()
        sim = Simulation(model, config)
        start_run!(sim); step!(sim); _interrupt!(sim); step!(sim); finish!(sim)
        @test sim.status == :interrupted && sim.clock.step == 2

        # log files of a run with output
        model, config = driver_case()
        config = Configuration(solvers=config.solvers, schemes=config.schemes, hardware=config.hardware,
            boundaries=config.boundaries, runtime=Runtime(iterations=3, write_interval=10, time_step=0.1))
        run!(Simulation(model, config; output=VTK()))
        @test occursin("status max_iterations", read("log.txt", String)) && countlines("residuals.csv") == 4

        model, config = driver_case(end_time=0.55)
        sim = run!(Simulation(model, config))
        @test sim.status == :max_iterations && sim.clock.step == 6
    end
end

@testset "diverged on request" begin
    log = XCALibre.Driver.RunLog{Float64}(())
    s = XCALibre.Driver._series!(log, :p, 1e-6)
    append!(s.initial_residual, [1e-3, 1e-2, 2.0])
    @test XCALibre.Driver.diverged(log, Diverged(growth=1e3, window=2))
    @test !XCALibre.Driver.diverged(log, Diverged(growth=1e4, window=2))
end

struct NoIterate <: AbstractAlgorithm end
struct NaNAt2 <: AbstractAlgorithm end
XCALibre.Driver.setup(::NaNAt2, state) = (;)
XCALibre.Driver.iterate!(s::Bound{NaNAt2}) = nothing
XCALibre.Driver.residuals(s::Bound{NaNAt2}) = (; balance=s.region.clock.step == 2 ? NaN : 1.0)
struct Recorder
    dirs::Vector{String}
end
XCALibre.Driver.write_output!(o::Recorder, sim) = push!(o.dirs, pwd())
XCALibre.Driver.setup(::NoIterate, state) = (;)
struct Counter <: AbstractAlgorithm end
XCALibre.Driver.setup(::Counter, state) = (; n=Ref(0))
XCALibre.Driver.iterate!(s::Bound{Counter}) = (s.n[] += 1; nothing)
XCALibre.Driver.residuals(s::Bound{Counter}) = (; balance=1.0/s.n[])

struct OnePass <: AbstractAlgorithm end
XCALibre.Driver.max_outer_loops(::Type{OnePass}) = 1
XCALibre.Driver.setup(::OnePass, state) = (;)

@testset "algorithm contract" begin
    region() = Region(:main, DRIVER_MESH, Clock(), (;), nothing)
    runtime = Runtime(iterations=4, write_interval=-1, time_step=1)
    @test_throws MissingMethodError XCALibre.Driver.built_on(Counter)
    @test_throws ArgumentError Simulation(region(), OnePass(); runtime, outer_loops=2)
    sim = Simulation(region(), NoIterate(); runtime)
    @test_throws MissingMethodError run!(sim)
    # a built-in algorithm binds from a region with no options
    model, config = XCALibre.Testing.cavity_case(iterations=1)
    @test Simulation(Region(:main, model.domain, Clock(), (;), config, model), SIMPLE(); runtime=config.runtime) isa Simulation
    # residuals of an algorithm that solves no equation are logged and tested by Converged()
    sim = run!(Simulation(region(), Counter(); runtime))
    @test sim.algorithm.n[] == 4 && sim.log.balance.initial_residual == [1.0, 1/2, 1/3, 1/4]
    @test XCALibre.Driver.first_pass(sim.algorithm) && XCALibre.Driver.last_pass(sim.algorithm)
    # a non-finite residual stops the run where it first appears; the fields go to failed/
    dir = mktempdir()
    out = Recorder(String[])
    sim = run!(Simulation(region(), NaNAt2(); directory=dir, output=out,
        runtime=Runtime(iterations=5, write_interval=10, time_step=1)))
    @test sim.status == :non_finite && sim.clock.step == 2
    @test sim.log.non_finite.name == :balance && sim.log.non_finite.step == 2
    @test realpath.(out.dirs) == [realpath(joinpath(dir, "failed"))]
    @test occursin("non-finite residual of balance", read(joinpath(dir, "log.txt"), String))
end

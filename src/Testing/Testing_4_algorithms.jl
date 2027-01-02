"""
    conduction_case(; transient=true, mesh=test_mesh_2d(8, 8), iterations=3)

A small heat-conduction case, `(model, config)`, built afresh on each call: `T` fixed on the
left and bottom patches, zero gradient on the others. For [`test_algorithm`](@ref) of an algorithm
built on `:energy`.
"""
function conduction_case(; transient=true, mesh=test_mesh_2d(8, 8), iterations=3)
    time = transient ? Transient() : Steady()
    model = Physics(time=time, solid=Solid{Uniform}(k=10.0, cp=500.0, rho=8000.0), energy=Energy{Conduction}(), domain=mesh)
    boundaries = assign(region=mesh, (T=[Dirichlet(:left, 10.0), Zerogradient(:right),
        Dirichlet(:bottom, 20.0), Zerogradient(:top)],))
    solvers = SolverSetup(solver=Cg(), preconditioner=Jacobi(), convergence=1e-8, relax=1.0, rtol=1e-4,
        atol=1e-10)
    schemes = Schemes(time=transient ? Euler : SteadyState, laplacian=Linear)
    runtime = Runtime(iterations=iterations, write_interval=-1, time_step=transient ? 0.1 : 1)
    model, Configuration(; solvers, schemes, runtime, hardware=Hardware(backend=CPU(), workgroup=1024),
        boundaries)
end

"""
    cavity_case(; transient=false, mesh=test_mesh_2d(8, 8), iterations=3, models=())

A small lid-driven cavity, `(model, config)`, laminar and incompressible, built afresh on each
call: the top patch moves at 1 m/s. For [`test_algorithm`](@ref) of an algorithm built on `:flow`,
and [`test_model`](@ref) of `models` that read the flow (each field they solve is 1 on the left
wall, zero-gradient on the others).
"""
function cavity_case(; transient=false, mesh=test_mesh_2d(8, 8), iterations=3, models=())
    time = transient ? Transient() : Steady()
    model = Physics(time=time, fluid=Fluid{Incompressible}(nu=1e-2), turbulence=RANS{Laminar}(),
        energy=Energy{Isothermal}(), domain=mesh, models=models)
    t = transient ? Euler : SteadyState
    own = _model_numerics(models, mesh, t)
    boundaries = assign(region=mesh, (
        U=[Wall(:left, [0.0, 0.0, 0.0]), Wall(:right, [0.0, 0.0, 0.0]), Wall(:bottom, [0.0, 0.0, 0.0]),
            Wall(:top, [1.0, 0.0, 0.0])],
        p=[Wall(:left), Wall(:right), Wall(:bottom), Wall(:top)], own.boundaries...))
    solvers = (
        U=SolverSetup(solver=Bicgstab(), preconditioner=Jacobi(), convergence=1e-8, relax=transient ? 1.0 : 0.8,
            rtol=1e-3),
        p=SolverSetup(solver=Cg(), preconditioner=Jacobi(), convergence=1e-8, relax=transient ? 1.0 : 0.2,
            rtol=1e-3), own.solvers...)
    schemes = (U=Schemes(time=t, divergence=Linear()), p=Schemes(time=t), own.schemes...)
    runtime = Runtime(iterations=iterations, write_interval=-1, time_step=transient ? 0.01 : 1)
    model, Configuration(; solvers, schemes, runtime, hardware=Hardware(backend=CPU(), workgroup=1024),
        boundaries)
end

"""
    test_algorithm(algorithm, case; outer_loops=(1,))

Conformance tests of an algorithm on the driver (`?AbstractAlgorithm` has the contract). `case()`
returns a fresh `(model, config)` on each call, e.g. [`cavity_case`](@ref) or
[`conduction_case`](@ref) with its keywords. For each number of outer passes:

- `built_on` and `slots` are declared; `setup` binds on the case (it returns a `NamedTuple`);
- `run!` ends at the iteration limit or converged, with finite residuals in the log;
- driving the same case with `start_run!`, `step!` and `finish!` gives the fields of `run!` bit
  for bit, so the algorithm keeps no state outside its bound parts and the clock.

Pass `outer_loops=(1, 2)` for a transient algorithm that supports more than one outer pass.
"""
function test_algorithm(algorithm::AbstractAlgorithm, case; outer_loops=(1,))
    T = typeof(algorithm)
    @testset "test_algorithm $(nameof(T))" begin
        @test Driver.built_on(T) isa Symbol
        @test Driver.slots(T) isa Tuple && all(s -> s isa AbstractSlot, Driver.slots(T))
        for n ∈ outer_loops
            cd(mktempdir()) do
                model, config = case()
                # never-written arrays may hold NaN, so the comparison is `isequal`
                sim = Simulation(model, config; algorithm, outer_loops=n)
                @test sim.algorithm isa Bound{T}
                run!(sim)
                @test sim.status ∈ (:max_iterations, :converged)
                @test !isempty(sim.log.names)
                @test all(s -> all(isfinite, sim.log.series[s].initial_residual), sim.log.names)
                model2, config2 = case()
                sim2 = start_run!(Simulation(model2, config2; algorithm, outer_loops=n))
                while sim2.status === :running
                    step!(sim2)
                end
                finish!(sim2)
                @test sim2.clock.step == sim.clock.step && sim2.clock.time == sim.clock.time
                @test isequal(map(_arrays, sim2.region.fields), map(_arrays, sim.region.fields))
            end
        end
    end
end

_arrays(f::AbstractScalarField) = _host(f.values)
_arrays(f::AbstractVectorField) = (_host(f.x.values), _host(f.y.values), _host(f.z.values))
_arrays(f) = f
_host(v::AbstractArray) = Array(v)
_host(v) = v # a constant

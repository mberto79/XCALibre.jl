"""
    conduction_case(; transient=true, mesh=test_mesh_2d(8, 8), iterations=3)

A small heat-conduction case, `(model, config, (; time, output))`, the arguments of `Simulation`, built
afresh on each call: `T` fixed on the left and bottom patches, zero gradient on the others; no files written.
For [`test_algorithm`](@ref) of an algorithm built on `:energy`.
"""
function conduction_case(; transient=true, mesh=test_mesh_2d(8, 8), iterations=3)
    model = Physics(material=ConductingSolid(kappa=10.0, cp=500.0, rho=8000.0),
        energy=Conduction(), domain=mesh)
    T = [Dirichlet(:left, 10.0), Zerogradient(:right), Dirichlet(:bottom, 20.0), Zerogradient(:top)]
    solvers = (T=SolverSetup(preconditioner=Jacobi(), rtol=1e-4, atol=1e-10),)
    model, Configuration(; solvers, schemes=(T=Schemes(laplacian=Corrected()),), boundaries=(; T)),
        _keywords(iterations, transient ? 0.1 : nothing)
end

"""
    cavity_case(; transient=false, mesh=test_mesh_2d(8, 8), iterations=3, models=())

A small lid-driven cavity, `(model, config, (; time, output))`, laminar and incompressible, built afresh on
each call: the top patch moves at 1 m/s. For [`test_algorithm`](@ref) of an algorithm built on `:flow`,
and [`test_model`](@ref) of `models` that read the flow (each field they solve is 1 on the left
wall, zero-gradient on the others).
"""
function cavity_case(; transient=false, mesh=test_mesh_2d(8, 8), iterations=3, models=())
    model = Physics(flow=Incompressible(), material=Newtonian(nu=1e-2),
        domain=mesh, models=models)
    own = _model_numerics(models, mesh)
    boundaries = (U=[Wall(:left, [0.0, 0.0, 0.0]), Wall(:right, [0.0, 0.0, 0.0]), Wall(:bottom, [0.0, 0.0, 0.0]),
            Wall(:top, [1.0, 0.0, 0.0])],
        p=[Wall(:left), Wall(:right), Wall(:bottom), Wall(:top)], own.boundaries...)
    solvers = (
        U=SolverSetup(preconditioner=Jacobi(), relax=transient ? 1.0 : 0.8, rtol=1e-3),
        p=SolverSetup(preconditioner=Jacobi(), relax=transient ? 1.0 : 0.2, rtol=1e-3), own.solvers...)
    schemes = (U=Schemes(divergence=Linear()), p=Schemes(), own.schemes...)
    model, Configuration(; solvers, schemes, boundaries), _keywords(iterations, transient ? 0.01 : nothing)
end

# the keywords of `Simulation` of a test case: its run length, no files
_keywords(iterations, dt) = (time=isnothing(dt) ? Steady(; iterations, stop_when=Converged(1e-8)) : Transient(; dt, iterations), output=nothing)

"""
    test_algorithm(algorithm, case; outer_loops=(1,))

Conformance tests of an algorithm on the driver (`?AbstractAlgorithm` has the contract). `case()`
returns fresh arguments of `Simulation`, `(model, config, keywords)`, on each call, e.g. [`cavity_case`](@ref) or
[`conduction_case`](@ref) with its keywords. For each number of outer passes:

- `built_on` and `slots` are declared; `setup` binds on the case (it returns a `NamedTuple`);
- `run!` ends at the iteration limit or converged, with finite residuals in the log;
- the gradients it keeps for its readers (`kept!`) are those of the fields at the end of the run;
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
                # never-written arrays may hold NaN, so the comparison is `isequal`
                sim = _simulation(case, algorithm, n)
                @test sim.algorithm isa Bound{T}
                run!(sim)
                @test sim.status ∈ (:max_iterations, :converged)
                @test !isempty(sim.log.names)
                @test all(s -> all(isfinite, sim.log.series[s].initial_residual), sim.log.names)
                @test all(e -> !isempty(e.method.fixed), filter(e -> Equations._has_matrix(e) && Equations._carries_continuity(sim.region, e.name), sim.region.equations))
                @test all(_is_current, (g for g ∈ values(sim.region.cache) if g isa Grad && g.kept[]))
                sim2 = start_run!(_simulation(case, algorithm, n))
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

"""
    bound(case; kw...)

The `Simulation` of a test case `(model, config, keywords)`, as [`conduction_case`](@ref) returns it; `kw` adds
keywords or replaces those of the case.
"""
bound((model, config, keywords); kw...) = Simulation(model, config; keywords..., kw...)

# the case run by `algorithm` with `outer_loops` passes
function _simulation(case, algorithm, outer_loops)
    model, config, kw = case()
    bound((model, @set(config.algorithm = algorithm), _with_passes(kw, outer_loops)))
end

_with_passes(kw, n) = kw.time isa Transient ? @set(kw.time.outer_loops = n) : kw

function _is_current(∇φ)
    kept = map(copy, _arrays(∇φ.result))
    grad!(∇φ)
    all(((a, b),) -> isapprox(a, b; rtol=1e-10, atol=1e-10), zip(kept, _arrays(∇φ.result)))
end
_arrays(f::Union{AbstractScalarField,AbstractVectorField,AbstractTensorField}) = map(_host, Fields.arrays(f))
_arrays(f) = f
_host(v::AbstractArray) = Array(v)
_host(v) = v # a constant

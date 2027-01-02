"""
    model_case(model; transient=true, mesh=test_mesh_2d(8, 4), iterations=4)

A small case, `(model, config)`, that runs `model` (an `AbstractModel`) alone on `ModelLoop`, built
afresh on each call: each field it solves is 1 on the left patch and zero-gradient on the others.
For [`test_model`](@ref).
"""
function model_case(model::AbstractModel; transient=true, mesh=test_mesh_2d(8, 4), iterations=4)
    own = _model_numerics((model,), mesh, transient ? Euler : SteadyState)
    Physics(time=transient ? Transient() : Steady(), domain=mesh, models=(model,)),
        Configuration(solvers=own.solvers, schemes=own.schemes, boundaries=assign(region=mesh, own.boundaries),
            runtime=Runtime(iterations=iterations, write_interval=-1, time_step=transient ? 0.1 : 1),
            hardware=Hardware(backend=CPU(), workgroup=1024))
end

# solvers, schemes and conditions of the fields `models` solve: 1 on the left patch, zero gradient on the others
function _model_numerics(models, mesh, time)
    specs = mapreduce(m -> pairs(ModelFramework.fields(m)), (a, b) -> (a..., b...), models; init=())
    solved = Tuple(n => s for (n, s) ∈ specs if s isa FieldSpec && s.solved)
    per(f) = NamedTuple{Tuple(first.(solved))}(map(f ∘ last, solved))
    (solvers=per(_ -> SolverSetup(solver=Bicgstab(), preconditioner=Jacobi(), convergence=1e-12, relax=1.0, rtol=1e-10,
            atol=1e-14)), schemes=per(_ -> Schemes(time=time)),
        boundaries=per(s -> [Dirichlet(:left, _unit(s)), (Zerogradient(b.name) for b ∈ mesh.boundaries if b.name !== :left)...]))
end
_unit(::FieldSpec{<:ScalarField}) = 1.0
_unit(::FieldSpec{<:VectorField}) = [1.0, 0.0, 0.0]

"""
    test_model(model, case=() -> model_case(model); steps=2)

Conformance tests of a model (`?AbstractModel` has the contract) in a run of `case()`, which returns a
fresh `(model, config)` holding it ([`model_case`](@ref) by default; a built-in model of `Physics`
takes a case of its own). For every model the case binds:

- `fields` declares `FieldSpec`s (or `ScalarSpec`, `PatchFieldSpec`), and the dependencies are names or `lagged` names;
- with state, `checkpoint_state` and `restore_state!` round trip;
- the run ends at the iteration limit or converged, with finite residuals;
- G1, state is restart-complete: after `steps` steps, `steps` more give the same fields as taking a
  snapshot, rebuilding every `setup` (`rebind!`), restoring the snapshot and taking them again.
"""
function test_model(model, case=() -> model_case(model); steps=2)
    @testset "test_model $(_title(model))" begin
        cd(mktempdir()) do
            sim = run!(Simulation(case()...))
            @test sim.status ∈ (:max_iterations, :converged)
            @test all(s -> all(isfinite, sim.log.series[s].initial_residual), sim.log.names)
            for b ∈ sim.algorithm.models
                @test ModelFramework.fields(b.params) isa NamedTuple &&
                    all(s -> s isa Union{FieldSpec,ScalarSpec,PatchFieldSpec}, ModelFramework.fields(b.params))
                @test all(d -> d isa Union{Symbol,ModelFramework.Lagged}, values(ModelFramework.reads(b.params)))
                st = Driver.checkpoint_state(b)
                st === nothing || (Driver.restore_state!(b, st); @test isequal(Driver.checkpoint_state(b), st))
            end
            ref, again = _g1(case, steps)
            @test first.(again) == first.(ref)
            @test [n for ((n, a), (_, b)) ∈ zip(ref, again) if !isequal(a, b)] == Symbol[] # the fields that differ
        end
    end
end
_title(m) = nameof(typeof(m))
_title(m::ModelFramework.Declared) = nameof(typeof(m.params))
_title(m::Union{ModelPhysics.AbstractModelContainer,Energy}) = nameof(typeof(m).parameters[1])

# the carried fields `steps` steps after a snapshot: run on, then rebuilt and restarted from it as from a checkpoint
# (its fields in, start!, then the whole snapshot back)
function _g1(case, steps)
    sim = start_run!(Simulation(case()...))
    _steps!(sim, steps)
    s = snapshot(sim)
    _steps!(sim, steps)
    ref = _carried(sim)
    finish!(sim)
    rebind!(sim, sim.region.domain)
    Driver._put_fields!(sim, s)
    restore!(start_run!(sim), s)
    _steps!(sim, steps)
    again = _carried(sim)
    finish!(sim)
    ref, again
end
_steps!(sim, n) = foreach(_ -> sim.status === :running && step!(sim), 1:n)
_carried(sim) = [n => map(Array, Driver._components(f)) for (n, f) ∈ Simulate.state_fields(sim.region)]

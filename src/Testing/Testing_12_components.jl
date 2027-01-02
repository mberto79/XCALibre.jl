"""
    test_component(component, case; steps=2)

Conformance tests of a component (`?AbstractComponent` has the contract) in the simulation `case(component; kw...)` returns:
a `Simulation(; components=(name = component, ...), kw...)` bound afresh on each call with a limit of `2steps` iterations or
more. For every component of the case:

- its ports are names or `:region => :patch` pairs, its fields `ScalarSpec`s or `PatchFieldSpec`s;
- its values, what its ports hold and its residuals stay finite, and each residual has a positive tolerance;
- `steps` steps taken again after `restore!`, and after a restart from a checkpoint, give the same values.
"""
function test_component(component::AbstractComponent, case; steps=2)
    @testset "test_component $(nameof(typeof(component)))" begin
        directory = mktempdir()
        run(; kw...) = start_run!(case(component; output=nothing, directory, kw...))
        state(sim) = deepcopy([(c.name, Driver.component_state(c).values, map(Array, Driver._patch_arrays(c)), residuals_of(c), map(p -> p.values, c.ports))
            for c ∈ sim.components])
        residuals_of(c) = ModelFramework.residuals(c.model)
        sim = run(checkpoint=Checkpoint(every=AtIteration(steps)))
        for c ∈ sim.components
            @test all(p -> p isa Union{Symbol,Pair{Symbol,Symbol}}, Driver._ports(c.model.params))
            @test all(s -> s isa Union{ScalarSpec,PatchFieldSpec}, ModelFramework.fields(c.model.params))
            @test all(n -> ModelFramework.convergence(c.model, n) > 0, keys(residuals_of(c)))
        end
        _steps!(sim, steps)
        s = snapshot(sim)
        _steps!(sim, steps)
        ref = state(sim)
        @test all(((_, values, patches, residuals, ports),) -> all(x -> all(y -> all(isfinite, y), x), (values..., patches..., residuals..., Iterators.flatten(ports)...)), ref)
        restore!(sim, s)
        _steps!(sim, steps)
        @test isequal(state(sim), ref)
        finish!(sim)
        again = run(restart=joinpath("checkpoints", string(steps)))
        _steps!(again, steps)
        @test isequal(state(again), ref)
        finish!(again)
    end
end

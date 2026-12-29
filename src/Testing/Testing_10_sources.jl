"""
    test_source(src; field=nothing, case=nothing)

Conformance tests for a source (`?AbstractSource` has the contract), run as a `@testset` (returned). `src` is
given in `sources` for `field` of `case()`, which returns a fresh `(model, config, keywords)`: by default
`cavity_case()` (`:U`) when `field` is `:U` or `:continuity`, else `conduction_case()` (`:T`).
- binds: what it names is found on the region and the equation of `field` takes it;
- `(Su, Sp)` inferred, allocation-free, finite, with `Sp ≤ 0` (the diagonal of a matrix) in every cell;
- runs in assembly: after start-up the equation assembles finite rows.
"""
function test_source(src; field=nothing, case=nothing)
    name = something(field, :T)
    (model, config, keywords) = something(case, name ∈ (:U, :continuity) ? cavity_case : conduction_case)()
    @testset "test_source($(nameof(typeof(src))))" begin
        model = @set model.sources = NamedTuple{(name,)}(((src,),))
        sim = Simulation(model, config; keywords...)
        e = only(filter(e -> hasproperty(e, :name) && name ∈ Simulate.source_keys(sim.region.models, e.name), sim.region.equations))
        s = only(filter(s -> s isa Discretise.PointSource, e.eqn.model.sources))
        cd(() -> Driver.start_run!(sim), mktempdir()) # start-up primes the fluxes the assembly reads
        assemble!(e) # makes what its formulas read
        @test all(_finite, _rows(e))
        step = StepData(sim.region.clock)
        @test (@inferred Discretise.coefficients(s, 1, step)) isa Tuple
        @test _allocations(Discretise.coefficients, s, 1, step) == 0
        results = [Discretise.coefficients(s, i, step) for i ∈ 1:length(Simulate.region_mesh(sim.region).cells)]
        @test all(((Su, Sp),) -> _finite(Su) && _finite(Sp), results)
        @test all(((Su, Sp),) -> all(≤(0), Discretise.diag_part(Sp)), results)
    end
end

# the assembled diagonal entries and right-hand sides
_rows(e) = e.unknown isa AbstractVectorField ?
    (Array(_nzval(e.eqn.equation.A)), Array(e.eqn.equation.bx), Array(e.eqn.equation.by), Array(e.eqn.equation.bz)) :
    (Array(_nzval(e.eqn.equation.A)), Array(e.eqn.equation.b))

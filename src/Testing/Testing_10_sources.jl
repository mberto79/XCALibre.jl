"""
    test_source(src; field=nothing, case=nothing)

Conformance tests for a source (`?AbstractSource` has the contract), run as a `@testset` (returned). `src` is
given in `sources` for `field` of `case()`, which returns a fresh `(model, config, keywords)`: by default
`cavity_case()` (`:U`) when `field` is `:U`, else `conduction_case()` (`:T`).
- binds: its dependencies resolve on the region and the equation of `field` takes it;
- pointwise: `source` inferred, allocation-free, finite, with `Sp ≤ 0` (the diagonal of a matrix) in every cell;
- field source: `update!` fills its field with finite values;
- runs in assembly: the equation assembles finite rows.
"""
function test_source(src; field=nothing, case=nothing)
    name = something(field, :T)
    (model, config, keywords) = something(case, name === :U ? cavity_case : conduction_case)()
    @testset "test_source($(nameof(typeof(src))))" begin
        model = @set model.sources = NamedTuple{(name,)}(((src,),))
        sim = Simulation(model, config; keywords...)
        e = only(filter(e -> hasproperty(e, :name) && e.name === name, sim.region.equations))
        bound = filter(s -> s isa Union{Discretise.PointSource,Discretise.FieldSource}, e.eqn.model.sources)
        @test length(bound) == 1
        s = only(bound)
        step = StepData(sim.region.clock)
        if s isa Discretise.PointSource
            n = length(Simulate.region_mesh(sim.region).cells)
            @test (@inferred source(s.src, 1, s.data, step)) isa Tuple
            @test _allocations(source, s.src, 1, s.data, step) == 0
            results = [source(s.src, i, s.data, step) for i ∈ 1:n]
            @test all(((Su, Sp),) -> _finite(Su) && _finite(Sp), results)
            @test all(((Su, Sp),) -> all(≤(0), Discretise.diag_part(Sp)), results)
        else
            ModelFramework.update!(s.src, s.field, s.data, sim.region.clock)
            @test all(_finite, _arrays(s.field))
        end
        assemble!(e)
        @test all(_finite, _rhs(e))
    end
end

_rhs(e) = e.unknown isa AbstractVectorField ? (Array(e.eqn.equation.bx), Array(e.eqn.equation.by)) :
    (Array(e.eqn.equation.b),)

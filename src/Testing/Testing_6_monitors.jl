"""
    test_monitor(monitor, case)

Conformance tests of a monitor (`?AbstractMonitor` has the contract) in a run of `case()`, which
returns fresh arguments of `Simulation`, `(model, config, keywords)` (e.g. [`cavity_case`](@ref)). Checks:

- it binds: it defines `update!`, `measure` or `table`, and all they name is found;
- in the run, its series has one line per due step of an iteration schedule (header aside), and
  `measure` is a `NamedTuple` of numbers and vectors with the same names on each call, `measure_units` dimensions of some of them;
- every field it declares in `fields(monitor)` is allocated by the simulation, and `outputs` are `name => field` pairs of those fields, on the region's mesh;
- a `table` is `label => column` pairs, the columns of equal length on rank 0;
- with state, `checkpoint_state` is a `NamedTuple` of numbers and arrays, and `restore_state!`
  puts back the state an update changed.
"""
function test_monitor(monitor::AbstractMonitor, case)
    @testset "test_monitor $(nameof(typeof(Driver.recorded(monitor).monitor)))" begin
        cd(mktempdir()) do
            sim = bound(case(); monitors=(monitor,))
            s = first(sim.monitors) # a transient run with output adds the default Courant after the user's monitors
            b, region, given = s.monitor, sim.region, s.given
            checked(() -> run!(sim))
            @test sim.status ∈ (:max_iterations, :converged)
            r = Driver.measure(b)
            if r !== nothing
                @test r isa NamedTuple && all(v -> Maths.number(v) isa Union{Number,StaticVector{3}}, r)
                @test keys(Driver.measure(b)) == keys(r)
                u = Driver.measure_units(b) # labels only names of the row
                @test u isa NamedTuple && keys(u) ⊆ keys(r) && all(d -> d isa Union{Nothing,SI.Dimension}, u)
                if given.every isa Iterations && all(p -> p isa Union{Nothing,AtIteration}, (given.start, given.stop))
                    lines = readlines(joinpath(sim.directory, s.file))
                    header = given.format isa TXT ? 0 : 1
                    @test length(lines) - header == length(_due_steps(given, sim.clock.step))
                end
            end
            t = Driver.table(b)
            t === nothing || @test t isa AbstractVector{<:Pair} &&
                (!is_report_rank(region.domain) || allequal(length(last(c)) for c ∈ t))
            @test all(((n, f),) -> f isa ScalarSpec || !isnothing(Simulate.shared_field(region, n)), pairs(Driver.fields(b.params)))
            for p ∈ Driver.outputs(b)
                if Fields.location(last(p)) isa AtPatch # values on one patch, made by its measure
                    @test p isa Pair && length(last(p).values) == length(last(p).faces)
                    continue
                end
                @test p isa Pair && last(p) isa AbstractField &&
                    length(last(p)) ∈ map(k -> length(getproperty(region.domain, k)), (:cells, :faces, :nodes)) # sized on the region's mesh
                @test haskey(Driver.fields(b.params), Symbol(first(p))) && Simulate.shared_field(region, Symbol(first(p))) === last(p)
            end
            st = Driver.checkpoint_state(b)
            if st !== nothing
                @test st isa NamedTuple && all(v -> v isa Union{Number,AbstractArray{<:Number},NamedTuple}, st)
                Driver.update!(b)
                Driver.restore_state!(b, st)
                @test isequal(Driver.checkpoint_state(b), st)
            end
        end
    end
end

# steps 1:n an iteration schedule fires at: start + k*every inside the window
function _due_steps((; every, start, stop), n)
    origin = start === nothing ? 0 : start.n
    first_step = start === nothing ? 1 : start.n
    last_step = stop === nothing ? n : min(stop.n, n)
    [k for k ∈ first_step:last_step if mod(k - origin, every.n) == 0]
end

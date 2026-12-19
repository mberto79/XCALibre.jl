"""
    test_monitor(monitor, case)

Conformance tests of a monitor (`?AbstractMonitor` has the contract) in a run of `case()`, which
returns a fresh `(model, config)` (e.g. [`cavity_case`](@ref)). `monitor` is an `AbstractMonitor`, or
a function of the case's model that makes one (today's monitors take field objects). Checks:

- it binds: `setup` returns an `AbstractMonitor` and its `every`, `start` and `stop` are schedules;
- in the run, its series has one line per due step of an iteration schedule (header aside), and
  `row` is a `NamedTuple` of numbers with the same names on each call;
- every field it declares in `fields(monitor)` is allocated by the simulation (`setup` allocates
  nothing), and `outputs` are `name => field` pairs of those fields, on the region's mesh;
- with state, `checkpoint_state` is a `NamedTuple` of numbers and arrays, and `restore_state!`
  puts back the state an update changed.
"""
function test_monitor(monitor, case)
    @testset "test_monitor $(monitor isa AbstractMonitor ? nameof(typeof(monitor)) : "made from the model")" begin
        cd(mktempdir()) do
            model, config = case()
            m = monitor isa AbstractMonitor ? monitor : monitor(model)
            c = config
            sim = Simulation(model, Configuration(; c.schemes, c.solvers, c.runtime, c.hardware, c.boundaries, postprocess=[m]))
            @test length(sim.monitors) == 1
            s = only(sim.monitors)
            b, region = s.monitor, sim.region
            @test b isa AbstractMonitor
            sched = Driver.monitor_schedule(b)
            run!(sim)
            @test sim.status ∈ (:max_iterations, :converged)
            r = Driver.row(b, region)
            if r !== nothing
                @test r isa NamedTuple && all(v -> v isa Number, r)
                @test keys(Driver.row(b, region)) == keys(r)
                if sched.every isa Iterations && all(p -> p isa Union{Nothing,AtIteration}, (sched.start, sched.stop))
                    lines = readlines(joinpath(sim.directory, s.file))
                    header = s.format isa TXT ? 0 : 1
                    @test length(lines) - header == length(_due_steps(sched, sim.clock.step))
                end
            end
            @test all(n -> !isnothing(Simulate.shared_field(region, n)), keys(Driver.fields(b)))
            for p ∈ Driver.outputs(b)
                @test p isa Pair && last(p) isa AbstractField &&
                    length(last(p)) ∈ map(k -> length(getproperty(region.domain, k)), (:cells, :faces, :nodes)) # sized on the region's mesh
                @test haskey(Driver.fields(b), Symbol(first(p))) && Simulate.shared_field(region, Symbol(first(p))) === last(p)
            end
            st = Driver.checkpoint_state(b)
            if st !== nothing
                @test st isa NamedTuple && all(v -> v isa Union{Number,AbstractArray{<:Number}}, st)
                Driver.update!(b, region)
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

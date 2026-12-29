export snapshot, restore!

# NEW SECTION. State carried from step to step

"""
    Snapshot

The state of a `Simulation` between two steps, held in memory (on the device of its fields): made by
`snapshot(sim)`, put back by `restore!(sim, s)`. `fields`: per region, `name => copies of the component arrays` of
every field it carries (`state_fields`); `state`: what is not a field, per component.
"""
struct Snapshot
    fields::Vector{Vector{Pair{Symbol,Tuple}}}
    state::NamedTuple
end

Base.show(io::IO, s::Snapshot) = print(io, "Snapshot(step=", s.state.clock.step, ", time=", s.state.clock.time,
    ", ", sum(length, s.fields), " fields)")

"""
    run_state(sim)

What `sim` carries from one step to the next besides its fields, one entry per component: the clock,
the schedules, the monitors, by region its algorithm and equations (`checkpoint_state` of each) and log, by interface
its log and the state of its law, by component its values, state and log, and the sizes of the series files (`log.txt`, `residuals.csv`, monitor files).
"""
function run_state(@nospecialize(sim::Simulation))
    c = sim.clock
    (; status=sim.status, clock=(; c.time, c.dt, c.dt_prev, c.step, c.history, sim.window.interval), due=map(_next, sim.due),
        monitors=map(s -> (; due=s.due.next, state=checkpoint_state(s.monitor), series=History(s.series)), sim.monitors),
        regions=(; (r.region.name => region_state(r) for r ∈ sim.runs)...),
        interfaces=(; (i.name => checkpoint_state(i) for i ∈ sim.interfaces)...),
        components=(; (c.name => checkpoint_state(c) for c ∈ sim.components)...), files=_file_sizes(sim))
end
region_state(@nospecialize(r::RegionRun)) = (; algorithm=checkpoint_state(r.algorithm), equations=_equations_state(r.region.equations),
    log=checkpoint_state(r.log), _boundaries_state(boundary_states(region_boundaries(r.region)))...)
_next(d::Due) = d.next
_next(::Nothing) = nothing
_boundaries_state(::Nothing) = (;)
_boundaries_state(s) = (; boundaries=s)

_equations_state(equations) = Tuple(checkpoint_state(e) for e ∈ equations)

"""
    snapshot(sim)

A copy, in memory, of the state `sim` carries from one step to the next: fields and their old levels,
the face flux and what else components carry (time-step control, monitor accumulators), the clock, the
schedules and the log. Taken between steps (before `start_run!`, between `step!`s or after `finish!`);
`restore!(sim, s)` returns `sim` to it, and the steps that follow repeat those taken after it. Files
written in between are not changed.
"""
snapshot(@nospecialize(sim::Simulation)) =
    Snapshot([Pair{Symbol,Tuple}[n => map(copy, arrays(f)) for (n, f) ∈ state_fields(r.region)] for r ∈ sim.runs],
        deepcopy(run_state(sim)))

"""
    restore!(sim, s::Snapshot)

Returns `sim` to the state of the snapshot `s` (taken of `sim` with `snapshot`): fields, clock,
schedules, monitors, log; the series files (`log.txt`, `residuals.csv`, monitor files) are cut back to
their length then. A run continues from it without starting afresh: the next step reads the restored
face flux and old levels. Called between steps, in a run or between runs.
"""
function restore!(@nospecialize(sim::Simulation), s::Snapshot)
    names(fs) = [first.(f) for f ∈ fs]
    carried = names(state_fields(r.region) for r ∈ sim.runs)
    carried == names(s.fields) || throw(ArgumentError("restore!: the snapshot holds the fields " *
        "$(join(Iterators.flatten(names(s.fields)), ", ")), this simulation carries $(join(Iterators.flatten(carried), ", "))"))
    _put_fields!(sim, s)
    st = s.state
    c = sim.clock
    c.time, c.dt, c.dt_prev, c.step, c.history, sim.window.interval = st.clock
    foreach((d, n) -> d === nothing || (d.next = n), sim.due, st.due)
    foreach((m, d) -> (m.due.next = d.due; restore_state!(m.monitor, d.state); restore_history!(m.series, d.series)),
        sim.monitors, st.monitors)
    foreach(restore_region!, sim.runs, st.regions)
    foreach(restore_state!, sim.interfaces, st.interfaces)
    foreach(restore_state!, sim.components, st.components)
    _cut_back!(sim, st.files)
    _restore_status!(sim, st.status)
    sim
end

function restore_region!(@nospecialize(r::RegionRun), st)
    restore_state!(r.algorithm, st.algorithm)
    foreach(restore_state!, r.region.equations, st.equations)
    restore_state!(r.log, st.log)
    haskey(st, :boundaries) && restore_boundary_states!(region_boundaries(r.region), st.boundaries)
    nothing
end

# per region, the fields given: the case's, none (`nothing`) of a snapshot's state is derived again
_put_fields!(sim, ::Nothing) = [r.region.register.given for r ∈ sim.runs]
_put_fields!(@nospecialize(sim), s::Snapshot) = map(sim.runs, s.fields) do r, saved
    foreach(((_, f), (_, a)) -> (foreach(copyto!, arrays(f), a); Fields.wrote!(f)), state_fields(r.region), saved)
end

# a snapshot before the first run starts it afresh (start!); any other continues, in this run (started by start_run!,
# not yet finished, whatever stop its last step met) or at the next
function _restore_status!(sim, status)
    in_run = sim.state.sigint
    if status === :ready
        in_run ? (_start_up!(sim, _put_fields!(sim, nothing)); sim.status = :running) : (sim.status = :ready)
    else
        sim.status = in_run ? :running : status === :running ? :stopped : status
    end
    nothing
end

# NEW SECTION. State of the algorithm and of the log

# the state of each part of a bound component (a time-step control); equations are kept by the region
checkpoint_state(b::Bound) = parts_state(b, keys(getfield(b, :parts)))
function parts_state(b, of)
    parts = getfield(b, :parts)
    names = Tuple(k for k ∈ of if !(parts[k] isa AbstractBoundEquation) && checkpoint_state(parts[k]) !== nothing)
    isempty(names) ? nothing : NamedTuple{names}(map(k -> checkpoint_state(parts[k]), names))
end
restore_state!(b::Bound, data::NamedTuple) = foreach(keys(data)) do k
    hasproperty(b, k) || throw(MissingMethodError(:restore_state!, typeof(b.params), "It has state of its own (`checkpoint_state`): " *
        "define `restore_state!(::Bound{<:$(nameof(typeof(b.params)))}, data)` to put it back."))
    restore_state!(getproperty(b, k), data[k])
end
# the region's models, each in its place
checkpoint_state(ms::Tuple{Vararg{Bound}}) = (st = map(checkpoint_state, ms); all(isnothing, st) ? nothing : st)
restore_state!(ms::Tuple{Vararg{Bound}}, data::Tuple) = foreach(restore_state!, ms, data)

# the log so far, held by length: restore! cuts it back
checkpoint_state(log::RunLog) = (; names=copy(log.names), series=History(getfield(log, :series)), log.non_finite,
    log.seconds)
function restore_state!(log::RunLog, data)
    restore_history!(getfield(log, :series), data.series)
    copy!(getfield(log, :names), data.names)
    log.non_finite = data.non_finite
    log.seconds = data.seconds
    nothing
end

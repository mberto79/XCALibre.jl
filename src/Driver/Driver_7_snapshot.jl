export snapshot, restore!

# NEW SECTION. State carried from step to step

"""
    Snapshot

The state of a `Simulation` between two steps, held in memory (on the device of its fields): made by
`snapshot(sim)`, put back by `restore!(sim, s)`. `fields`: `name => copies of the component arrays` of
every field the region carries (`state_fields`); `state`: what is not a field, per component.
"""
struct Snapshot
    fields::Vector{Pair{Symbol,Tuple}}
    state::NamedTuple
end

Base.show(io::IO, s::Snapshot) = print(io, "Snapshot(step=", s.state.clock.step, ", time=", s.state.clock.time,
    ", ", length(s.fields), " fields)")

# component arrays of a field or of a tuple of arrays (state kept outside the registry until 8b)
_components(a::AbstractArray) = (a,)
_components(t::Tuple) = t

"""
    run_state(sim)

What `sim` carries from one step to the next besides its fields, one entry per component: the clock,
the schedules, the monitors, the algorithm and the equations (`checkpoint_state` of each), the log and
the sizes of the series files (`log.txt`, `residuals.csv`, monitor files).
"""
function run_state(@nospecialize(sim::Simulation))
    c = sim.clock
    (; status=sim.status, clock=(; c.time, c.dt, c.dt_prev, c.step, c.history), due=map(_next, sim.due),
        monitors=map(s -> (; due=s.due.next, state=checkpoint_state(s.monitor), series=History(s.series)), sim.monitors),
        algorithm=checkpoint_state(sim.algorithm), equations=_equations_state(sim.region.equations),
        log=checkpoint_state(sim.log), files=_file_sizes(sim), _boundaries_state(boundary_states(region_boundaries(sim.region)))...)
end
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
snapshot(@nospecialize(sim::Simulation)) = _launched(sim) do
    Snapshot(Pair{Symbol,Tuple}[n => map(copy, _components(f)) for (n, f) ∈ state_fields(sim.region)],
        deepcopy(run_state(sim)))
end

"""
    restore!(sim, s::Snapshot)

Returns `sim` to the state of the snapshot `s` (taken of `sim` with `snapshot`): fields, clock,
schedules, monitors, log; the series files (`log.txt`, `residuals.csv`, monitor files) are cut back to
their length then. A run continues from it without starting afresh: the next step reads the restored
face flux and old levels. Called between steps, in a run or between runs.
"""
function restore!(@nospecialize(sim::Simulation), s::Snapshot)
    fields = state_fields(sim.region)
    first.(fields) == first.(s.fields) || throw(ArgumentError(
        "restore!: the snapshot holds the fields $(join(first.(s.fields), ", ")), this simulation carries " *
        join(first.(fields), ", ")))
    _put_fields!(sim, s)
    st = s.state
    c = sim.clock
    c.time, c.dt, c.dt_prev, c.step, c.history = st.clock
    foreach((d, n) -> d === nothing || (d.next = n), sim.due, st.due)
    foreach((m, d) -> (m.due.next = d.due; restore_state!(m.monitor, d.state); restore_history!(m.series, d.series)),
        sim.monitors, st.monitors)
    restore_state!(sim.algorithm, st.algorithm)
    foreach(restore_state!, sim.region.equations, st.equations)
    restore_state!(sim.log, st.log)
    haskey(st, :boundaries) && restore_boundary_states!(region_boundaries(sim.region), st.boundaries)
    _cut_back!(sim, st.files)
    _restore_status!(sim, st.status)
    sim
end

# the fields given: the case's, none of a snapshot's state is derived again
_put_fields!(sim, ::Nothing) = sim.region.given
_put_fields!(@nospecialize(sim), s::Snapshot) = (_launched(sim) do
    foreach(((_, f), (_, a)) -> foreach(copyto!, _components(f), a), state_fields(sim.region), s.fields)
end; nothing)

# a snapshot before the first run starts it afresh (start!); any other continues, in this run (started by start_run!,
# not yet finished, whatever stop its last step met) or at the next
function _restore_status!(sim, status)
    in_run = sim.state.sigint
    if status === :ready
        in_run ? (_launched(() -> start_up!(sim, sim.region.given), sim); sim.status = :running) : (sim.status = :ready)
    else
        sim.status = in_run ? :running : status === :running ? :stopped : status
    end
    nothing
end

# NEW SECTION. State of the algorithm and of the log

# the state of each part `setup` returned (a time-step control); equations are kept by the region
function checkpoint_state(b::Bound)
    parts = getfield(b, :parts)
    names = Tuple(k for k ∈ keys(parts) if !(parts[k] isa AbstractBoundEquation) && checkpoint_state(parts[k]) !== nothing)
    isempty(names) ? nothing : NamedTuple{names}(map(k -> checkpoint_state(parts[k]), names))
end
restore_state!(b::Bound, data::NamedTuple) = foreach(k -> restore_state!(getproperty(b, k), data[k]), keys(data))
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

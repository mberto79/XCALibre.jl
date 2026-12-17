export AbstractMonitor, CSV, TXT, TextTable

# NEW SECTION. Monitor contract

"""
    AbstractMonitor

Supertype of run-time monitors (`FieldAverage`, `Probe`, ...): objects a simulation holds and the
driver updates on their region, each on its own schedule. A monitor implements (from
`XCALibre.Driver`; import them to add methods):

- `update!(monitor, region)`: required. Called when its schedule fires; an accumulating monitor is
  called every step of its window.
- `setup(monitor, region)`: optional. Resolves the fields and patches of `region` and allocates, once
  when the simulation is built; returns the monitor the driver keeps (default: the monitor itself).
- `row(monitor, region)`: optional. A `NamedTuple` of numbers appended to the monitor's time series
  when its schedule fires; default `nothing`, no series. Every rank calls it: reduce with
  [`allreduce`](@ref).
- `outputs(monitor)`: optional. `name => field` pairs written with the results; default `()`.
- `finish!(monitor, region)`: optional. At the end of each run, before the final write.
- `checkpoint_state(monitor)` and `restore_state!(monitor, data)`: optional, both or neither. State
  that is not a field (a sample count), as a `NamedTuple` of numbers and small arrays; default
  `nothing`, no state.
- `accumulates(::Type{<:MyMonitor})`: optional. `true` for a monitor updated every step of its window
  and written on its schedule (an average); default `false`.

The schedule is read from the monitor's fields `every` (`Iterations(n)` or `TimeInterval(Δt)`,
default `Iterations(1)`), `start` and `stop` (`AtIteration(n)`, `AtTime(t)` or `nothing`); `every`
counts from `start`. The time series goes to `postProcessing/<name>.csv`, with a header line, a
`time` column and one column per entry of the row; `name` is the field `name`, or the kind and
the `field` or `patch` it names; the field `format` selects `CSV()` (default), `TXT()` or
`TextTable()`. Series are flushed when the results are written and at the end of the run.
`XCALibre.Testing.test_monitor` checks a monitor; `docs/templates/monitor_template.jl` is one.
"""
abstract type AbstractMonitor end

"""
    update!(monitor, region)

Updates `monitor` from `region` when its schedule fires. Required: a simulation refuses a monitor without it.
"""
function update! end

setup(m::AbstractMonitor, region) = m

"""
    row(monitor, region)

The entry of `monitor`'s time series when its schedule fires: a `NamedTuple` of numbers, the same
names every time; `nothing` (the default) for a monitor without a series. Called on every rank.
"""
row(m::AbstractMonitor, region) = nothing

"""
    outputs(monitor)

`name => field` pairs of `monitor` written with the results (an average, a Q-criterion); `()` by default.
"""
outputs(m::AbstractMonitor) = ()

finish!(m::AbstractMonitor, region) = nothing

"""
    checkpoint_state(x)

State of `x` that is not a field, as a `NamedTuple` of numbers and small arrays, put back by
`restore_state!(x, data)`; `nothing` (the default) when `x` has none.
"""
checkpoint_state(m::AbstractMonitor) = nothing

"""
    restore_state!(x, data)

Puts back the state `checkpoint_state(x)` returned. Required with `checkpoint_state`.
"""
restore_state!(m::AbstractMonitor, ::Nothing) = nothing
restore_state!(m::AbstractMonitor, data) = throw(MissingMethodError(:restore_state!, typeof(m),
    "It has state (`checkpoint_state`): define `restore_state!(monitor::$(nameof(typeof(m))), data)` to put it back."))

"""
    accumulates(::Type{<:AbstractMonitor})

Whether a monitor is updated every step of its window (and written on its schedule); `false` by default.
"""
accumulates(::Type{<:AbstractMonitor}) = false

# NEW SECTION. Schedule, name and series of a monitor

_field_or(m, f, default) = hasproperty(m, f) ? getproperty(m, f) : default

# the monitor's schedule, from its fields; a bare number is refused with the wrapper to use
function monitor_schedule(m)
    every = something(_field_or(m, :every, nothing), Iterations(1))
    start, stop = _field_or(m, :start, nothing), _field_or(m, :stop, nothing)
    every isa Union{Iterations,TimeInterval} || _bare(m, :every, every, "Iterations(n) or TimeInterval(Δt)")
    start isa Union{Nothing,AtIteration,AtTime} || _bare(m, :start, start, "AtIteration(n) or AtTime(t)")
    stop isa Union{Nothing,AtIteration,AtTime} || _bare(m, :stop, stop, "AtIteration(n) or AtTime(t)")
    (; every, start, stop)
end
_bare(m, f, v, fix) = throw(ArgumentError("$(nameof(typeof(m))): $f = $v is not a schedule; give $fix"))

# kind and the field or patch named, unless the monitor has a name
function monitor_name(m)
    name = _field_or(m, :name, nothing)
    name === nothing || return String(name)
    parts = (lowercase(String(nameof(typeof(m)))), (String(getproperty(m, f)) for f ∈ (:field, :patch)
        if hasproperty(m, f) && getproperty(m, f) isa Symbol)...)
    join(parts, '_')
end

"""
    CSV()

Time-series format: comma-separated values with a header line (the default).
"""
struct CSV end

"""
    TXT()

Time-series format: values separated by one space, without a header line.
"""
struct TXT end

"""
    TextTable()

Time-series format: a header line and columns aligned for reading.
"""
struct TextTable end

const _COLUMN = 24 # the longest Float64 printed in full

series_format(m) = _field_or(m, :format, CSV())
series_file(m) = joinpath("postProcessing", monitor_name(m) * _extension(series_format(m)))
_extension(::CSV) = ".csv"
_extension(::TXT) = ".txt"
_extension(::TextTable) = ".dat"
_series_header(io, ::CSV, names) = println(io, join(("time", names...), ','))
_series_header(io, ::TXT, names) = nothing
_series_header(io, ::TextTable, names) = println(io, join(lpad.(("time", String.(names)...), _COLUMN), ' '))
_series_line(io, ::CSV, t, vals) = println(io, join((t, vals...), ','))
_series_line(io, ::TXT, t, vals) = println(io, join((t, vals...), ' '))
_series_line(io, ::TextTable, t, vals) = println(io, join(lpad.(string.((t, vals...)), _COLUMN), ' '))

# NEW SECTION. Monitors as the driver keeps them

# a bound monitor, its schedule (the next due point and its window) and its time series (rank 0 writes)
mutable struct Scheduled{M,D<:Due,A,B,F}
    monitor::M
    due::D
    start::A
    stop::B
    file::String # relative to the case directory
    format::F
    io::Union{Nothing,IOStream}
    append::Bool
end

_bind_monitors(::Nothing, region, solver) = ()
_bind_monitors(ms, region, solver) = map(m -> _scheduled(_bind_monitor(m, region, solver), region), Tuple(ms))

# the adapter binds today's Qcriterion to the strain rate of its algorithm
function _bind_monitor(m, region, solver)
    m isa AbstractMonitor || throw(ArgumentError("a monitor is an AbstractMonitor, got $(typeof(m))"))
    bound = setup(m, region)
    bound isa AbstractMonitor || throw(ArgumentError(
        "setup(::$(nameof(typeof(m))), region) must return the monitor to keep, got $(typeof(bound))"))
    hasmethod(update!, Tuple{typeof(bound),typeof(region)}) || throw(MissingMethodError(:update!, typeof(bound),
        "Define `update!(monitor::$(nameof(typeof(bound))), region)`; it may do nothing when the monitor only has a `row`."))
    bound
end

function _scheduled(m, region)
    (; every, start, stop) = monitor_schedule(m)
    Scheduled(m, due_from(every, region.clock, _origin(every, start)), start, stop, series_file(m), series_format(m),
        nothing, false)
end
# a period counts from the start of its window when both are in iterations or both in time
_origin(::Iterations, s::AtIteration) = s.n
_origin(::TimeInterval, s::AtTime) = s.t
_origin(every, start) = zero(_period(every))

_started(::Nothing, c) = true
_started(s::Union{AtIteration,AtTime}, c) = _position(s, c) >= _point(s)
_stopped(::Nothing, c) = false
_stopped(s::AtIteration, c) = c.step > s.n
_stopped(s::AtTime, c) = c.time - 1e-6*abs(c.dt) > s.t
_point(s::AtIteration) = s.n
_point(s::AtTime) = s.t

# at the end of each step: accumulators every step of their window, the others when due; then the row
function _update_monitors!(sim)
    r = sim.region
    foreach(s -> _update_monitor!(s, r, sim), sim.monitors)
end
function _update_monitor!(s::Scheduled, r, sim)
    c = r.clock
    _started(s.start, c) && !_stopped(s.stop, c) || return
    due = due!(s.due, c)
    (due || accumulates(typeof(s.monitor))) && update!(s.monitor, r)
    due && _row!(s, r, sim)
    nothing
end

function _row!(s, r, sim)
    vals = row(s.monitor, r)
    (vals === nothing || !is_root(r)) && return
    io = _series_io!(s, sim, keys(vals))
    _series_line(io, s.format, r.clock.time, values(vals))
end

# opened at the first row of a run: a new series on a new simulation, appended to on a continued or restarted one
function _series_io!(s, sim, names)
    s.io === nothing || return s.io
    path = joinpath(sim.directory, s.file)
    mkpath(dirname(path))
    s.io = open(path, s.append ? "a" : "w")
    s.append = true
    position(s.io) == 0 && _series_header(s.io, s.format, names)
    s.io
end

_start_series!(sim) = foreach(s -> s.append |= sim.clock.step > 0, sim.monitors)
_flush_series(sim) = foreach(s -> s.io === nothing || flush(s.io), sim.monitors)
_close_series(sim) = foreach(s -> s.io === nothing || (close(s.io); s.io = nothing), sim.monitors)
_finish_monitors!(sim) = foreach(s -> finish!(s.monitor, sim.region), sim.monitors)

# fields of the monitors, written with the results through the output's writer
function _write_monitor_outputs(sim, writer)
    fields = mapreduce(s -> outputs(s.monitor), (a, b) -> (a..., b...), sim.monitors; init=())
    isempty(fields) && return
    r = sim.region
    c = r.clock
    save_postprocessing(c.step, c.time, domain(r), writer, r.numerics.boundaries, ((String(n), f) for (n, f) ∈ fields)...)
end

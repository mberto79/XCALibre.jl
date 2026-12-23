export AbstractMonitor, CSV, TXT, TextTable

# NEW SECTION. Monitor contract

"""
    AbstractMonitor

Supertype of run-time monitors (`FieldAverage`, `Probe`, ...): objects a simulation holds and the
driver updates on their region, each on its own schedule. A monitor implements (from
`XCALibre.Driver`; import them to add methods):

- `update!(monitor, region)`: required. Called when its schedule fires; an accumulating monitor is
  called every step of its window.
- `fields(monitor)`: optional. The fields it writes, `name => FieldSpec` (a `NamedTuple`;
  `FieldSpec(Like{:U})` for a field like `U`), allocated by the simulation; default none.
- `setup(monitor, region)`: optional. Resolves the fields and patches of `region`, its own declared
  fields among them, once when the simulation is built; it allocates nothing. Returns the monitor the
  driver keeps (default: the monitor itself).
- `row(monitor, region)`: optional. A `NamedTuple` of numbers appended to the monitor's time series
  when its schedule fires; default `nothing`, no series. Every rank calls it: reduce with
  [`allreduce`](@ref).
- `table(monitor, region)`: optional. `label => column` pairs (columns of equal length on rank 0), written whole to
  `postProcessing/<name>/<step>.csv` when its schedule fires; default `nothing`, no table. Every rank calls it.
- `row_units(monitor, region)`: optional. The dimension (`SI.Dimension`) of entries of the row, by name,
  labelling the series' header (`Fx [N]`) and `describe(sim)`; default none. Not collective: one rank may call it.
- `outputs(monitor)`: optional. `name => field` pairs written with the results; default `()`.
- `finish!(monitor, region)`: optional. At the end of each run, before the final write.
- `checkpoint_state(monitor)` and `restore_state!(monitor, data)`: optional, both or neither. State
  that is not a field (the accumulated weight of an average), as a `NamedTuple` of numbers and small arrays; default
  `nothing`, no state.
- `accumulates(::Type{<:MyMonitor})`: optional. `true` for a monitor updated every step of its window
  and written on its schedule (an average); default `false`.

The schedule is read from the monitor's fields `every` (`Iterations(n)` or `TimeInterval(Δt)`,
default `Iterations(1)`), `start` and `stop` (`AtIteration(n)`, `AtTime(t)` or `nothing`); `every`
counts from `start`. The time series goes to `postProcessing/<name>.csv`, with a header line, a
`time` column and one column per entry of the row; `name` is the field `name`, or the kind and
the `field` or `patch` it names; the field `format` selects `CSV()` (default), `TXT()` or
`TextTable()`. Each line is flushed when written.
`XCALibre.Testing.test_monitor` checks a monitor; `docs/templates/monitor_template.jl` is one.
"""
abstract type AbstractMonitor end

# with several regions, `Forces(:fluid => :wall)` is `:fluid => Forces(:wall)`: a monitor and the region it watches
(::Type{M})((region, x)::Pair{Symbol}, args...; kw...) where M<:AbstractMonitor = region => M(x, args...; kw...)

"""
    update!(monitor, region)

Updates `monitor` from `region` when its schedule fires. Required: a simulation refuses a monitor without it.
"""
update!(monitor::AbstractMonitor, region)

setup(m::AbstractMonitor, region) = m
fields(::AbstractMonitor) = (;)

"""
    row(monitor, region)

The entry of `monitor`'s time series when its schedule fires: a `NamedTuple` of numbers, the same
names every time; `nothing` (the default) for a monitor without a series. Called on every rank.
"""
row(m::AbstractMonitor, region) = nothing

"""
    table(monitor, region)

The table of `monitor` when its schedule fires: `label => column` pairs whose columns, of equal length, are read on
rank 0 (a sample of the cells); `nothing` (the default) for a monitor without one. Called on every rank.
"""
table(m::AbstractMonitor, region) = nothing

"""
    row_units(monitor, region)

The dimensions of entries of `monitor`'s row, `name => SI.Dimension` (a `NamedTuple`, any subset of the row's
names), labelling the header of its series (`Fx [N]`, `Cd [-]`); `(;)` by default. Not collective: the rank that
writes the series calls it alone.
"""
row_units(m::AbstractMonitor, region) = (;)

"""
    outputs(monitor)

`name => field` pairs of `monitor` written with the results (an average, a Q-criterion); `()` by default.
"""
outputs(m::AbstractMonitor) = ()

contract(::Type{<:AbstractMonitor}) = (required=(update!,),
    optional=(fields, setup, row, table, row_units, outputs, finish!, checkpoint_state, restore_state!, accumulates))

finish!(m::AbstractMonitor, region) = nothing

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
    parts = (lowercase(String(nameof(typeof(m)))), (_name_part(getproperty(m, f)) for f ∈ (:field, :patch)
        if hasproperty(m, f) && _named_by(getproperty(m, f)))...)
    join(parts, '_')
end
_named_by(x) = x isa Symbol || x isa Tuple{Vararg{Symbol}}
_name_part(x::Symbol) = String(x)
_name_part(x::Tuple) = join(x, '_')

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
series_file(m, folder="") = joinpath("postProcessing", folder, monitor_name(m) * _extension(series_format(m)))
_extension(::CSV) = ".csv"
_extension(::TXT) = ".txt"
_extension(::TextTable) = ".dat"
_label(n, d) = d === nothing ? String(n) : "$n [$d]"
_series_header(io, ::CSV, labels) = println(io, join(labels, ','))
_series_header(io, ::TXT, labels) = nothing
_series_header(io, ::TextTable, labels) = println(io, join(lpad.(labels, _COLUMN), ' '))
_series_line(io, f, t, vals) = _line(io, f, (t, vals...))
_line(io, ::CSV, vals) = println(io, join(vals, ','))
_line(io, ::TXT, vals) = println(io, join(vals, ' '))
_line(io, ::TextTable, vals) = println(io, join(lpad.(string.(vals), _COLUMN), ' '))

# NEW SECTION. Monitors as the driver keeps them

# a bound monitor, its schedule (the next due point and its window) and its time series (rank 0 writes);
# the rows of a monitor `stop_when` reads are kept on every rank too
mutable struct Scheduled{M,D<:Due,A,B,F}
    monitor::M
    const owner::Any # the RegionRun it watches, or the Simulation for one that spans regions
    due::D
    start::A
    stop::B
    file::String # relative to the case directory
    format::F
    io::Union{Nothing,IOStream}
    append::Bool
    series::Vector{NamedTuple}
    keep::Bool
end

_monitor_list(::Nothing) = ()
_monitor_list(m::Union{AbstractMonitor,Pair}) = (m,)
_monitor_list(ms) = Tuple(ms)

# each monitor bound on what it watches; a transient run with output adds a Courant monitor to each region whose control
# computes Courant numbers
function _bind_monitors(monitors, sim)
    owned = map(m -> _owned(m, sim), _monitor_list(monitors))
    default(r) = !isnothing(sim.output) && _courant_default(r.algorithm.dt_control) && !any(((m, o),) -> m isa Courant && o === r, owned)
    owned = (owned..., (Courant() => r for r ∈ sim.runs if default(r))...)
    isnothing(sim.output) || (owned = (owned..., (ComponentValues(c) => sim for c ∈ sim.components if has_values(c))...))
    files = map(((m, o),) -> series_file(m, _folder(sim, o)), owned)
    allunique(files) || throw(ArgumentError("two monitors are named " *
        "$(first(splitext(basename(first(f for f ∈ files if count(==(f), files) > 1))))) (their file and stop_when name): give one `name=`"))
    map(owned) do (m, o)
        o isa RegionRun || return _scheduled(_bind_monitor(m, sim), sim, o)
        _launched(() -> _scheduled(_bind_monitor(with_control(m, o.algorithm.dt_control), o.region), sim, o), o)
    end
end

# whether a monitor watches the whole simulation (an interface between its regions), which its functions then receive
# in place of a region
spans_regions(m::AbstractMonitor) = false

# a monitor with the region it watches: the one named, or the one that has the fields and patches it names
_owned((name, m)::Pair{Symbol}, sim) = (_check_monitor(m); m => find_run(sim, name))
function _owned(m, sim)
    _check_monitor(m)
    spans_regions(m) && return m => sim
    length(sim.runs) == 1 && return m => only(sim.runs)
    found = filter(r -> watches(m, r), sim.runs)
    length(found) == 1 && return m => only(found)
    throw(ArgumentError("$(nameof(typeof(m))) ($(monitor_name(m))): $(isempty(found) ? "no region has" : "several regions have") " *
        "what it watches; name its region, `:$(first(sim.runs).region.name) => $(nameof(typeof(m)))(...)`; the regions are $(_region_names(sim))"))
end
_check_monitor(m) = m isa AbstractMonitor || throw(ArgumentError("a monitor is an AbstractMonitor, got $(typeof(m))"))

# whether region `r` has every field and patch `m` names
watches(m::AbstractMonitor, r) = has_field(r.region, _field_or(m, :field, ())) && has_patch(r.region, _field_or(m, :patch, ()))

function _bind_monitor(m, region)
    region isa Region && foreach(((n, s),) -> _declare!(region, n, s, m), pairs(fields(m)))
    bound = setup(m, region)
    bound isa AbstractMonitor || throw(ArgumentError(
        "setup(::$(nameof(typeof(m))), region) must return the monitor to keep, got $(typeof(bound))"))
    hasmethod(update!, Tuple{typeof(bound),typeof(region)}) || throw(MissingMethodError(:update!, typeof(bound),
        "Define `update!(monitor::$(nameof(typeof(bound))), region)`; it may do nothing when the monitor only has a `row`."))
    bound
end

# a monitor's declared field: allocated, held by the registry under `name` for its setup and other readers
function _declare!(region, n, spec, m)
    (haskey(region.declarations, n) || !isnothing(lookup(region, n))) && throw(ArgumentError(
        "$(model_name(m)) declares `$n`, which the region already has: give the monitor another name"))
    f = _allocate(spec, region, m)
    region.declarations[n] = _resolved(spec, f, region)
    share!(region, n, f)
end
_allocate(spec, region, m) = allocate(spec, mesh(region))
_allocate(::FieldSpec{Like{n}}, region, m) where n = zero(cell_field(m, n, registered(region, n, m)))

# the cell values a monitor reads: a constant, face or node field is refused by name
cell_field(m, n, φ::Union{ScalarField,VectorField}) = φ
cell_field(m, n, φ) = throw(ArgumentError("$(model_name(m)) reads the cell values of `$n`, a " *
    "$(nameof(typeof(φ))) here: give a cell scalar or vector field"))
_resolved(spec, f, region) = spec
_resolved(s::FieldSpec{Like{n}}, f, region) where n = FieldSpec(typeof(f).name.wrapper; s.solved, s.bounds, s.output,
    s.predicted, units=something(s.units, field_units(region, n), Some(nothing)), s.range)

function _scheduled(m, sim, owner)
    (; every, start, stop) = monitor_schedule(m)
    Scheduled(m, owner, due_from(every, sim.clock, _origin(every, start)), start, stop, series_file(m, _folder(sim, owner)), series_format(m),
        nothing, false, NamedTuple[], false)
end
_folder(::Simulation, ::Simulation) = ""
_watched(s::Scheduled) = s.owner isa RegionRun ? s.owner.region : s.owner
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
_update_monitors!(sim) = foreach(s -> _on_owner(() -> _update_monitor!(s, _watched(s), sim), s), sim.monitors)
_on_owner(f, s) = s.owner isa RegionRun ? _launched(f, s.owner) : f()
function _update_monitor!(s::Scheduled, r, sim)
    c = r.clock
    _started(s.start, c) && !_stopped(s.stop, c) || return
    due = due!(s.due, c)
    (due || accumulates(typeof(s.monitor))) && update!(s.monitor, r)
    due && (_row!(s, r, sim); _table!(s, r, sim))
    nothing
end

function _table!(s, r, sim)
    t = table(s.monitor, r)
    (t === nothing || isempty(t) || !is_root(r)) && return
    path = joinpath(sim.directory, first(splitext(s.file)), string(r.clock.step) * _extension(s.format))
    mkpath(dirname(path))
    open(path, "w") do io
        _series_header(io, s.format, first.(t))
        foreach(j -> _line(io, s.format, (last(c)[j] for c ∈ t)), eachindex(last(first(t))))
    end
end

function _row!(s, r, sim)
    vals = row(s.monitor, r)
    vals !== nothing && s.keep && push!(s.series, vals)
    (vals === nothing || !is_root(r)) && return
    io = _series_io!(s, sim, keys(vals))
    _series_line(io, s.format, r.clock.time, values(vals))
    flush(io) # a run that stops early keeps every row, as residuals.csv
end

# opened at the first row of a run: a new series on a new simulation, appended to on a continued or restarted one
function _series_io!(s, sim, names)
    s.io === nothing || return s.io
    path = joinpath(sim.directory, s.file)
    mkpath(dirname(path))
    s.io = open(path, s.append ? "a" : "w")
    s.append = true
    position(s.io) == 0 || return s.io
    units = row_units(s.monitor, _watched(s))
    _series_header(s.io, s.format, (_label(:time, sim.transient ? SI.time : nothing), (_label(n, get(units, n, nothing)) for n ∈ names)...))
    s.io
end

_start_series!(sim) = foreach(s -> s.append |= sim.clock.step > 0, sim.monitors)
_close_series(sim) = foreach(s -> s.io === nothing || (close(s.io); s.io = nothing), sim.monitors)
_finish_monitors!(sim) = foreach(s -> _on_owner(() -> finish!(s.monitor, _watched(s)), s), sim.monitors)

# fields of the monitors, written with the results through the output's writer
function _write_monitor_outputs(sim, run)
    fields = mapreduce(s -> s.owner === run ? outputs(s.monitor) : (), (a, b) -> (a..., b...), sim.monitors; init=())
    isempty(fields) && return
    r = run.region
    save_postprocessing(r.clock.step, output_time(sim), domain(r), run.output.writer, r.numerics.boundaries, ((String(n), f, field_units(r, Symbol(n))) for (n, f) ∈ fields)...)
end

# NEW SECTION. Stops on monitored values

# the monitors a stop reads keep their rows; a stop naming no monitor is refused when the simulation is built
function _watch!(monitors, stops)
    for c ∈ stops
        c isa Union{Converged{Symbol},Below} || continue
        i = findfirst(s -> monitor_name(s.monitor) == String(c.monitor), monitors)
        i === nothing && throw(ArgumentError("stop_when: no monitor named $(c.monitor); the monitors are " *
            join((monitor_name(s.monitor) for s ∈ monitors), ", ")))
        monitors[i].keep = true
    end
    nothing
end

# whether a stop is met: the residuals (Converged()) or the series of a monitor
met(::Converged{Nothing}, sim) = all(r -> converged(r.log), sim.runs) && all(i -> converged(i.log), sim.interfaces) &&
    all(settled, sim.components)
function met(c::Converged{Symbol}, sim)
    v = _column(sim, c)
    length(v) >= c.window || return false
    w = @view v[end-c.window+1:end]
    maximum(w) - minimum(w) <= c.rtol*abs(sum(w)/c.window)
end
met(c::Below, sim) = (v = _column(sim, c); !isempty(v) && abs(last(v)) < c.tol)

function _column(sim, c)
    s = sim.monitors[findfirst(s -> monitor_name(s.monitor) == String(c.monitor), sim.monitors)]
    isempty(s.series) && return Float64[]
    haskey(first(s.series), c.column) || throw(ArgumentError("stop_when: monitor $(c.monitor) has no column " *
        "$(c.column); its columns are $(join(keys(first(s.series)), ", "))"))
    [Float64(getproperty(r, c.column)) for r ∈ s.series]
end

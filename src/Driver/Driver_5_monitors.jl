export AbstractMonitor, Recorded, CSV, TXT, TextTable

# NEW SECTION. Monitor contract

"""
    AbstractMonitor

Supertype of run-time monitors (`FieldAverage`, `Probe`, ...): what a simulation computes from a region during a run, for
the results or a time series. A monitor is a parameter struct, plain data, bound to its region as a model is; it
implements (from `XCALibre.Driver`; import them to add methods) at least one of `update!`, `row` and `table`:

- `fields(monitor)`: the fields it writes, `name => FieldSpec` (a `NamedTuple`; `FieldSpec(Like{:U})` for a field like
  `U`, or like one it reads), allocated by the simulation; default none. A `ScalarSpec` is a number kept from step to step, checkpointed;
  so are the fields of a monitor that `accumulates`.
- `dependencies(monitor)`: what it reads of the region: a field by its name, `:p`; its gradient, `grad(:T)`; its values at the faces,
  `face(:p)`; or a formula of names, `@field(:U ⋅ grad(:T))`, also `face(@field(:p + :rho*(:U⋅:U)/2))`; default none.
- `setup(monitor, state)`: a `NamedTuple` of what it needs beside them, made once when the simulation is built;
  `state` holds the region and its declared and read fields by name.
- `update!(monitor)`: called when its schedule fires; an accumulating monitor is called every step of its window.
- `row(monitor)`: a `NamedTuple` of numbers appended to its time series when its schedule fires; default `nothing`, no
  series. Every rank calls it: reduce with [`allreduce`](@ref).
- `table(monitor)`: `label => column` pairs (columns of equal length on rank 0), written whole to
  `postProcessing/<name>/<step>.csv` when its schedule fires; default `nothing`, no table. Every rank calls it.
- `row_units(monitor)`: the dimension (`SI.Dimension`) of entries of the row, by name, labelling the series' header
  (`Fx [N]`) and `describe(sim)`; default none. Not collective: one rank may call it.
- `outputs(monitor)`: `name => field` pairs written with the results; default the fields it declares with `output=true`.
- `finish!(monitor)`: at the end of each run, before the final write.
- `checkpoint_state(monitor)` and `restore_state!(monitor, data)`, both or neither: state that is neither a `ScalarSpec` nor
  a field marked with `restart_data!`, as a `NamedTuple` of numbers and small arrays.
- `accumulates(::Type{<:MyMonitor})`: `true` for a monitor updated every step of its window and written on its schedule
  (an average), whose fields a checkpoint keeps; default `false`.

In all but the first three `monitor` is a `Bound`: `monitor.params` the struct, `monitor.region`, and by name its fields,
what it reads and what `setup` returned. When it is taken and where its series goes is no part of it: the keywords of
[`Recorded`](@ref), which the constructor of every monitor takes (`Forces(:wall; every=Iterations(10))`).
`XCALibre.Testing.test_monitor` checks a monitor; `docs/templates/monitor_template.jl` is one.
"""
abstract type AbstractMonitor end

"""
    Recorded(monitor; every=Iterations(1), start=nothing, stop=nothing, name=nothing, format=CSV())

`monitor` taken every `every` (`Iterations(n)` or `TimeInterval(Δt)`, counted from `start`) within the window `start` to
`stop` (`AtIteration(n)`, `AtTime(t)` or `nothing`). Its time series is `postProcessing/<name>.csv`: a header line, the
`time` and a column per entry of its row, each line flushed when written; `name` is by default the kind of the monitor
and the field or patch it names. `format`: `CSV()`, `TXT()` or `TextTable()`. A monitor constructed with these keywords
is made this way.
"""
struct Recorded{M<:AbstractMonitor,E,S,B,N,F} <: AbstractMonitor
    monitor::M
    every::E
    start::S
    stop::B
    name::N
    format::F
end
function Recorded(m::AbstractMonitor; every=Iterations(1), start=nothing, stop=nothing, name=nothing, format=CSV())
    refuse(f, v, fix) = throw(ArgumentError("$(nameof(typeof(m))): $f = $v is not a schedule; give $fix"))
    every isa Union{Iterations,TimeInterval} || refuse(:every, every, "Iterations(n) or TimeInterval(Δt)")
    start isa Union{Nothing,AtIteration,AtTime} || refuse(:start, start, "AtIteration(n) or AtTime(t)")
    stop isa Union{Nothing,AtIteration,AtTime} || refuse(:stop, stop, "AtIteration(n) or AtTime(t)")
    Recorded(m, every, start, stop, isnothing(name) ? nothing : String(name), format)
end
recorded(m::Recorded) = m
recorded(m::AbstractMonitor) = Recorded(m)

# the schedule keywords of every monitor: those of its own constructor go to the more specific method it defines
(::Type{M})(args...; schedule...) where M<:AbstractMonitor =
    isempty(schedule) ? throw(MethodError(M, args)) : Recorded(M(args...); schedule...)

# with several regions, `Forces(:fluid => :wall)` is `:fluid => Forces(:wall)`: a monitor and the region it watches
(::Type{M})((region, x)::Pair{Symbol}, args...; kw...) where M<:AbstractMonitor = region => M(x, args...; kw...)

update!(::Bound{<:AbstractMonitor}) = nothing
setup(m::AbstractMonitor, state) = (;)

"""
    row(monitor)

The entry of `monitor`'s time series when its schedule fires: a `NamedTuple` of numbers, the same
names every time; `nothing` (the default) for a monitor without a series. Called on every rank.
"""
row(::Bound{<:AbstractMonitor}) = nothing

"""
    table(monitor)

The table of `monitor` when its schedule fires: `label => column` pairs whose columns, of equal length, are read on
rank 0 (a sample of the cells); `nothing` (the default) for a monitor without one. Called on every rank.
"""
table(::Bound{<:AbstractMonitor}) = nothing

"""
    row_units(monitor)

The dimensions of entries of `monitor`'s row, `name => SI.Dimension` (a `NamedTuple`, any subset of the row's
names), labelling the header of its series (`Fx [N]`, `Cd [-]`); `(;)` by default. Not collective: the rank that
writes the series calls it alone.
"""
row_units(::Bound{<:AbstractMonitor}) = (;)

"""
    outputs(monitor)

`name => field` pairs of `monitor` written with the results: by default the fields it declares with `output=true`.
"""
outputs(m::Bound{<:AbstractMonitor}) =
    Tuple(String(n) => getproperty(m, n) for (n, s) ∈ pairs(fields(m.params)) if s isa FieldSpec && s.output)

contract(::Type{<:AbstractMonitor}) = (required=(), optional=(update!, row, table, fields, dependencies, setup, row_units,
    outputs, finish!, checkpoint_state, restore_state!, accumulates))

finish!(::Bound{<:AbstractMonitor}) = nothing

restore_state!(::Bound{<:AbstractMonitor}, ::Nothing) = nothing

"""
    accumulates(::Type{<:AbstractMonitor})

Whether a monitor is updated every step of its window (and written on its schedule); `false` by default.
"""
accumulates(::Type{<:AbstractMonitor}) = false

# NEW SECTION. Name and series of a monitor

_field_or(m, f, default) = hasproperty(m, f) ? getproperty(m, f) : default

# the name given to its series, or that of the field it writes, or its kind and the field or patch it names
monitor_name(m::Recorded) = something(m.name, monitor_name(m.monitor))
function monitor_name(m)
    hasproperty(m, :name) && return String(m.name)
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

series_file(m::Recorded, folder="") = series_file(m.monitor, m, folder)
series_file(::AbstractMonitor, m::Recorded, folder) = joinpath("postProcessing", folder, monitor_name(m) * _extension(m.format))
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

# a monitor as given and bound, the next point its schedule is due and its time series (rank 0 writes); the rows of a
# monitor `stop_when` reads are kept on every rank too
mutable struct Scheduled{M<:Bound,R<:Recorded,D<:Due}
    monitor::M
    const given::R
    const owner::Any # the RegionRun it watches, or the Simulation for one that spans regions
    due::D
    file::String # relative to the case directory
    io::Union{Nothing,IOStream}
    append::Bool
    series::Vector{NamedTuple}
    keep::Bool
end
kind(s::Scheduled) = s.given.monitor
monitor_name(s::Scheduled) = monitor_name(s.given)

_monitor_list(::Nothing) = ()
_monitor_list(m::Union{AbstractMonitor,Pair}) = (m,)
_monitor_list(ms) = Tuple(ms)

# each monitor bound on what it watches; a transient run with output adds a Courant monitor to each region whose control
# computes Courant numbers
function _bind_monitors(monitors, sim)
    owned = map(m -> _owned(m, sim), _monitor_list(monitors))
    default(r) = !isnothing(sim.output) && monitors_courant(r.algorithm.dt_control) && !any(((m, o),) -> m.monitor isa Courant && o === r, owned)
    owned = (owned..., (Recorded(Courant()) => r for r ∈ sim.runs if default(r))...)
    isnothing(sim.output) || (owned = (owned..., (Recorded(ComponentValues(c)) => sim for c ∈ sim.components if has_values(c))...))
    files = map(((m, o),) -> series_file(m, _folder(sim, o)), owned)
    allunique(files) || throw(ArgumentError("two monitors are named " *
        "$(first(splitext(basename(first(f for f ∈ files if count(==(f), files) > 1))))) (their file and stop_when name): give one `name=`"))
    map((m, file) -> _scheduled(first(m), sim, last(m), file), owned, files)
end

# whether a monitor watches the whole simulation (an interface between its regions), which its functions then receive
# in place of a region
spans_regions(m::AbstractMonitor) = false

# a monitor with the region it watches: the one named, or the one that has the fields and patches it names
_owned((name, m)::Pair{Symbol}, sim) = _recorded(m) => find_run(sim, name)
function _owned(m, sim)
    r = _recorded(m)
    m = r.monitor
    spans_regions(m) && return r => sim
    length(sim.runs) == 1 && return r => only(sim.runs)
    found = filter(run -> watches(m, run), sim.runs)
    length(found) == 1 && return r => only(found)
    throw(ArgumentError("$(nameof(typeof(m))) ($(monitor_name(m))): $(isempty(found) ? "no region has" : "several regions have") " *
        "what it watches; name its region, `:$(first(sim.runs).region.name) => $(nameof(typeof(m)))(...)`; the regions are $(_region_names(sim))"))
end
_recorded(m) = m isa AbstractMonitor ? recorded(m) : throw(ArgumentError("a monitor is an AbstractMonitor, got $(typeof(m))"))

# whether region `r` has every field and patch `m` names
watches(m::AbstractMonitor, r) = has_field(r.region, _field_or(m, :field, ())) && has_patch(r.region, _field_or(m, :patch, ()))

# `m` bound on what it watches; `held`: its fields when it has them already
function bind_monitor(m, region, held=(;))
    deps = map(d -> _dependency(d, region, m), reads(m))
    own = NamedTuple(n => haskey(held, n) ? held[n] : _declare!(region, n, s, m, deps) for (n, s) ∈ pairs(fields(m)))
    accumulates(typeof(m)) && foreach((n, f) -> f isa AbstractField && restart_data!(region, n, f), keys(own), values(own))
    parts = setup(m, (; region, own..., deps...))
    parts isa NamedTuple || throw(ArgumentError("setup(::$(nameof(typeof(m))), state) must return a NamedTuple, got $(typeof(parts))"))
    bound = Bound(m, merge(own, deps, parts), region)
    any(f -> _defined(f, bound), (update!, row, table)) || throw(MissingMethodError(:update!, typeof(m),
        "Define `update!(monitor::Bound{<:$(nameof(typeof(m)))})`, `row` or `table`."))
    bound
end
_defined(f, bound) = which(f, Tuple{typeof(bound)}) != which(f, Tuple{Bound{AbstractMonitor,@NamedTuple{},Nothing}})
_own_fields(b::Bound) = (names = keys(fields(b.params)); NamedTuple{names}(map(n -> getproperty(b, n), names)))
# bound again on the region its simulation rebuilt, with its fields and state
function rebind_monitor!(s::Scheduled)
    s.owner isa RegionRun || return
    state = checkpoint_state(s.monitor)
    s.monitor = _launched(() -> bind_monitor(kind(s), s.owner.region, _own_fields(s.monitor)), s.owner)
    restore_state!(s.monitor, state)
end

# a monitor's declared number is its own; a field is held by the registry under `name` for other readers
_declare!(region, n, spec::ScalarSpec, m, deps) = allocate(spec, mesh(region))
function _declare!(region, n, spec, m, deps)
    isnothing(lookup(region, n)) || throw(ArgumentError(
        "$(model_name(m)) declares `$n`, which the region already has: give the monitor another name"))
    f = _allocate(spec, region, m, deps)
    declare!(region, n, _resolved(spec, f, region, m), m)
    share!(region, n, f)
end
_allocate(spec, region, m, deps) = allocate(spec, mesh(region))
_allocate(::FieldSpec{Like{n}}, region, m, deps) where n = like(m, haskey(deps, n) ? deps[n] : registered(region, n, m), region)

# a new cell field for values like those of φ
like(m, φ, region) = (check_cells(m, φ); _cell_field(value_like(φ), mesh(region)))
_cell_field(::Number, mesh) = ScalarField(mesh)
_cell_field(::StaticVector{3}, mesh) = VectorField(mesh)
# a monitor that reads cell values refuses a constant, face or node field by name
check_cells(m, φ::Union{ScalarField,VectorField,Pointwise,Quantity}) = nothing
check_cells(m, φ) = throw(ArgumentError("$(model_name(m)) reads the cell values of `$(_field_or(m, :field, ""))`, a " *
    "$(nameof(typeof(φ))) here: give a cell scalar or vector field"))
_resolved(spec, f, region, m) = spec
_resolved(s::FieldSpec{Like{n}}, f, region, m) where n = FieldSpec(typeof(f).name.wrapper; s.solved, s.bounds, s.output,
    s.predicted, units=something(s.units, _units_of(region, get(reads(m), n, n)), Some(nothing)), s.range)
# the units of a field by its name; a formula states none
_units_of(region, name::Symbol) = field_units(region, name)
_units_of(region, x) = nothing

function _scheduled(m::Recorded, sim, owner, file)
    bound = owner isa RegionRun ? _launched(() -> bind_monitor(m.monitor, owner.region), owner) : bind_monitor(m.monitor, sim)
    Scheduled(bound, m, owner, due_from(m.every, sim.clock, _origin(m.every, m.start)), file, nothing, false, NamedTuple[], false)
end
_folder(::Simulation, ::Simulation) = ""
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
_update_monitors!(sim) = foreach(s -> _on_owner(() -> _update_monitor!(s, sim), s), sim.monitors)
_on_owner(f, s) = s.owner isa RegionRun ? _launched(f, s.owner) : f()
function _update_monitor!(s::Scheduled, sim)
    c, m = sim.clock, s.given
    _started(m.start, c) && !_stopped(m.stop, c) || return
    due = due!(s.due, c)
    (due || accumulates(typeof(m.monitor))) && update!(s.monitor)
    due && (_row!(s, sim); _table!(s, sim))
    nothing
end

function _table!(s, sim)
    t, format = table(s.monitor), s.given.format
    (t === nothing || isempty(t) || !is_root(s.monitor.region)) && return
    path = joinpath(sim.directory, first(splitext(s.file)), string(sim.clock.step) * _extension(format))
    mkpath(dirname(path))
    open(path, "w") do io
        _series_header(io, format, first.(t))
        foreach(j -> _line(io, format, (last(c)[j] for c ∈ t)), eachindex(last(first(t))))
    end
end

function _row!(s, sim)
    vals = row(s.monitor)
    vals !== nothing && s.keep && push!(s.series, vals)
    (vals === nothing || !is_root(s.monitor.region)) && return
    io = _series_io!(s, sim, keys(vals))
    _series_line(io, s.given.format, sim.clock.time, values(vals))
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
    units = row_units(s.monitor)
    _series_header(s.io, s.given.format, (_label(:time, transient(sim) ? SI.time : nothing), (_label(n, get(units, n, nothing)) for n ∈ names)...))
    s.io
end

_start_series!(sim) = foreach(s -> s.append |= sim.clock.step > 0, sim.monitors)
_close_series(sim) = foreach(s -> s.io === nothing || (close(s.io); s.io = nothing), sim.monitors)
_finish_monitors!(sim) = foreach(s -> _on_owner(() -> finish!(s.monitor), s), sim.monitors)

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
        c isa Union{Settled,Below} || continue
        i = findfirst(s -> monitor_name(s) == String(c.monitor), monitors)
        i === nothing && throw(ArgumentError("stop_when: no monitor named $(c.monitor); the monitors are " *
            join((monitor_name(s) for s ∈ monitors), ", ")))
        monitors[i].keep = true
    end
    nothing
end

# whether a stop is met: the residuals or the series of a monitor
met(c::Converged, sim) = all(r -> converged(r.log, c), sim.runs) && all(i -> converged(i.log), sim.interfaces) &&
    all(settled, sim.components)
function met(c::Settled, sim)
    v = _column(sim, c)
    length(v) >= c.window || return false
    w = @view v[end-c.window+1:end]
    maximum(w) - minimum(w) <= c.rtol*abs(sum(w)/c.window)
end
met(c::Below, sim) = (v = _column(sim, c); !isempty(v) && abs(last(v)) < c.tol)

function _column(sim, c)
    s = sim.monitors[findfirst(s -> monitor_name(s) == String(c.monitor), sim.monitors)]
    isempty(s.series) && return Float64[]
    haskey(first(s.series), c.column) || throw(ArgumentError("stop_when: monitor $(c.monitor) has no column " *
        "$(c.column); its columns are $(join(keys(first(s.series)), ", "))"))
    [Float64(getproperty(r, c.column)) for r ∈ s.series]
end

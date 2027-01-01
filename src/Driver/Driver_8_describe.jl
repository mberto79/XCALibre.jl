export describe

# NEW SECTION. A simulation as data

"""
    describe(sim::Simulation)

`sim` as plain data (fields of numbers, strings, tuples and vectors, read as from a `NamedTuple`;
`show` prints it as a summary): package version and commit, Julia version, backend, threads and
ranks; the mesh; the models, algorithm, schemes, solvers and boundary conditions with their
parameters; each field with its type, location (`"cell"`, `"node"`, `"face"` or `"uniform"`), the equation that
solves it (`solved`, `nothing` for a derived field), the bounds that equation keeps, whether it is
written, and its smallest and largest value now; the bound equations, the monitors and the run
settings (`time`, stops, output, checkpoints, restart, the case directory relative to the working
directory). With several regions the mesh, models, numerics, fields, equations and monitors are those of each, in `regions`
under its name. Works before `run!`. A run with output on writes it at its start as `case.json` in the
case directory. Collective on a distributed mesh: call it on every rank.

    describe(T::Type)

An extension point (`describe(AbstractMonitor)`) or one of its kinds (`describe(Probe)`): its fields
with their types and defaults, constructor keywords and the contract functions, required and
optional, with those the kind defines itself. `XCALibre.components()` lists the kinds.
"""
function describe(sim::Simulation)
    m = _mesh(sim)
    parts = map(r -> _describe_region(sim, r), sim.runs)
    Description((; xcalibre=(version=_version(), commit=is_report_rank(m) ? _commit() : nothing), julia=string(VERSION),
        backend=string(nameof(typeof(_get_backend(_mesh(sim))))),
        threads=Threads.nthreads(), ranks=n_ranks(m), transient=transient(sim),
        (length(parts) == 1 && isempty(sim.components) ? only(parts) : (; regions=NamedTuple(r.region.name => p for (r, p) ∈ zip(sim.runs, parts)),
            interfaces=[_describe_interface(i) for i ∈ sim.interfaces], components=NamedTuple(c.name => _describe_component(c) for c ∈ sim.components),
            monitors=[_data(s.given) for s ∈ sim.monitors if s.owner === sim]))...,
        run=(time=_data(sim.time), stop_at=_data(sim.stop_at), output=_data(sim.output),
            checkpoint=_data(sim.checkpoint), restart=_data(sim.restart), directory=relpath(sim.directory),
            step=sim.clock.step, clock_time=sim.clock.time)))
end

_describe_interface(i) = (; i.name, sides=[NamedTuple{(:region, :patch)}(place(s)) for s ∈ i.sides], law=_data(i.law), i.log.rtol)
_describe_component(c) = (; model=_data(c.model.params), ports=[repr(p) for p ∈ _ports(c.model.params)],
    values=NamedTuple(n => _data(v[]) for (n, v) ∈ pairs(_values(c))))
function _describe_region(sim, run)
    r = run.region
    m, n = mesh(r), r.numerics
    written = Set(first.(entries(r, :output)))
    (; mesh=(dimensions=_dims(m), cells=global_sum(n_owned_cells(m), m), patches=[b.name for b ∈ _boundaries(m)]),
        models=_data(r.models), algorithm=_data(run.algorithm.params), update_order=_update_order(run.algorithm),
        (k => _data(getproperty(n, k)) for k ∈ (:schemes, :solvers, :boundaries) if hasproperty(n, k))...,
        fields=[(; _describe_field(name, f, name ∈ written, m, r.equations)..., units=_unit_name(field_units(r, name)))
            for (name, f) ∈ pairs(r.fields)],
        equations=[e.name for e ∈ r.equations],
        monitors=[(; _data(s.given)..., units=map(_unit_name, measure_units(s.monitor))) for s ∈ sim.monitors if s.owner === run])
end

# the models in update order, with their slot and each read marked "this pass" or "previous pass"
_update_order(solver) = [(model=model_name(m.params), slot=string(nameof(typeof(slot(solver.params, m.params)))),
    reads=[(name=n, pass=behind(solver.params, solver.models, i, n) ? "previous pass" : "this pass")
        for n ∈ read_names(m.params) if !isnothing(lookup(m.region, n)) && n ∉ keys(fields(m.params))]) for (i, m) ∈ _in_update_order(solver)]
_in_update_order(s) = [(i, s.models[i]) for i ∈ sort(eachindex(s.models); by=i -> _position(s.params, s.models, i))]

function _describe_field(name, f, written, m, equations)
    cs = f isa Union{ScalarField,VectorField} ? arrays(f) : ()
    own = n_owned_cells(m)
    lo = [global_min(Float64(minimum(view(c, 1:own); init=typemax(eltype(c)))), m) for c ∈ cs]
    hi = [-global_min(-Float64(maximum(view(c, 1:own); init=typemin(eltype(c)))), m) for c ∈ cs]
    single(x) = isempty(x) ? nothing : length(x) == 1 ? only(x) : x
    (; _field_role(name, f, written, equations)..., min=single(lo), max=single(hi))
end
_describe_field(name, f::ConstantScalar, written, m, equations) =
    (; _field_role(name, f, written, equations)..., min=f.values, max=f.values)

# the type, location, solving equation and its bounds of a field
function _field_role(name, f, written, equations)
    i = findfirst(e -> hasproperty(e, :unknown) && e.unknown === f, equations)
    e = isnothing(i) ? nothing : equations[i]
    (; name, type=string(nameof(typeof(f))), location=_location_name(f), solved=isnothing(e) ? nothing : e.name,
        bounds=_bounds_name(e), written)
end
_unit_name(::Nothing) = nothing
_unit_name(d::SI.Dimension) = string(d)
_bounds_name(e) = !hasproperty(e, :bounds) || isempty(e.bounds) ? nothing : Equations._bounds_string(e.bounds)
_location_name(f) = _location_name(Fields.location(f))
_location_name(::ConstantScalar) = "uniform"
_location_name(::AtCell) = "cell"
_location_name(::AtNode) = "node"
_location_name(::Nothing) = "face"

# the git commit of the package source, `nothing` outside a git checkout
function _commit()
    dir = pkgdir(parentmodule(@__MODULE__))
    ispath(joinpath(dir, ".git")) || return nothing
    try readchomp(pipeline(`git -C $dir rev-parse HEAD`; stderr=devnull)) catch; nothing end
end

# NEW SECTION. Plain data of an object: its type name and fields, arrays and fields summarised

_data(x) = _data(x, 0)
_data(x::Union{Number,AbstractString,Symbol,Nothing}, d) = x
_data(x::Union{Function,Module}, d) = string(nameof(x))
_data(x::Union{Type,IO,Ptr,AbstractField,AbstractDomain}, d) = x isa Type ? string(x) : string(nameof(typeof(x)))
_data(x::Union{Tuple,NamedTuple}, d) = map(v -> _data(v, d + 1), x)
_data(x::ConstantScalar, d) = x.values
_data(s::Settings, d) = _data(getfield(s, :entries), d) # as the case gives them
_data(s::Schemes, d) = (; type="Schemes", (n => _data(getfield(s, n), d + 1) for n ∈ (:divergence, :laplacian, :gradient, :limiter, :interpolation))...)
_data(x::Declared, d) = _data(x.params, d) # the description, not its fields
_data(::Val{x}, d) where x = string(x)
_data(r::Recorded, d) = (; _record(_data(r.monitor, d))..., every=_data(r.every), start=_data(r.start), stop=_data(r.stop),
    series=monitor_name(r), format=_data(r.format))
_record(kind::String) = (type=kind,)
_record(data) = data
_data(x::AbstractRange, d) = string(x)
_data(o::Output, d) = (type="Output", format=_data(o.format, d + 1), fields=_data(o.fields, d + 1), every=_data(o.every, d + 1),
    directory=o.directory === nothing ? nothing : relpath(o.directory))
_data(x::AbstractDict, d) = Dict(string(k) => _data(v, d + 1) for (k, v) ∈ x)
_data(x::Pair, d) = (_data(x.first, d + 1), _data(x.second, d + 1))
_data(x::AbstractArray, d) = length(x) <= 8 ? [_data(v, d + 1) for v ∈ Array(x)] : summary(x)
# compiled once, not per type: describe walks every kind of the package
Base.@nospecializeinfer function _data(@nospecialize(x), d)
    T = typeof(x)
    name = string(nameof(T))
    (nfields(x) == 0 || d >= 4) && return name
    merge((; type=name), NamedTuple(f => isdefined(x, f) ? _data(getfield(x, f), d + 1) : nothing for f ∈ fieldnames(T)))
end

# NEW SECTION. The description of a simulation: data read as a NamedTuple, shown as a summary

struct Description{T<:NamedTuple}
    data::T
end
Base.getproperty(d::Description, s::Symbol) = getproperty(getfield(d, :data), s)
Base.propertynames(d::Description) = propertynames(getfield(d, :data))
Base.keys(d::Description) = keys(getfield(d, :data))
Base.getindex(d::Description, s::Symbol) = getfield(d, :data)[s]
Base.haskey(d::Description, s::Symbol) = haskey(getfield(d, :data), s)
Base.NamedTuple(d::Description) = getfield(d, :data)

function Base.show(io::IO, ::MIME"text/plain", d::Description)
    x = NamedTuple(d)
    row(k, v) = println(io, rpad(k, 11), v)
    row("XCALibre", "$(x.xcalibre.version)$(x.xcalibre.commit === nothing ? "" : " ($(first(x.xcalibre.commit, 8)))") · " *
        "Julia $(x.julia) · $(x.backend), $(x.threads) threads · $(x.ranks) rank(s)")
    if haskey(d, :regions)
        for (name, r) ∈ pairs(x.regions)
            row("region", name)
            _show_region(io, row, r, x.transient)
        end
        foreach(i -> row("interface", "$(i.name) $(join(("$(s.region).$(s.patch)" for s ∈ i.sides), " - ")), $(something(_kind(i.law), "no law"))"), x.interfaces)
        foreach(((name, c),) -> row("component", "$name $(_kind(c.model)), ports $(join(c.ports, ", "))"), pairs(x.components))
        row("monitors", _monitor_kinds(x))
    else
        _show_region(io, row, x, x.transient)
    end
    print(io, rpad("run", 11), "step $(x.run.step), time $(x.run.time), directory $(x.run.directory)")
end
function _show_region(io, row, x, transient)
    (; dimensions, cells, patches) = x[:mesh]
    row("mesh", "$(dimensions)D, $cells cells, patches $(join(patches, ", "))")
    models = x.models isa NamedTuple ? join(("$k $(_kind(v))" for (k, v) ∈ pairs(x.models) if k ∉ (:type, :domain, :boundary_info) &&
        _kind(v) !== nothing), " · ") : string(x.models)
    row("models", models)
    row("algorithm", "$(_kind(x.algorithm))$(transient ? ", transient" : ", steady")")
    row("equations", join(x.equations, ", "))
    println(io, "fields")
    cols = [("name", f -> string(f.name)), ("units", f -> something(f.units, "-")), ("location", f -> f.location), ("solved", f -> something(f.solved, "-")),
        ("bounds", f -> something(f.bounds, "-")), ("written", f -> f.written ? "yes" : "no"),
        ("min", f -> _range(f.min)), ("max", f -> _range(f.max))]
    cells = [[string(c(f)) for (_, c) ∈ cols] for f ∈ x.fields]
    widths = [maximum(length, (h, (r[i] for r ∈ cells)...)) for (i, (h, _)) ∈ enumerate(cols)]
    line(r) = println(io, rstrip("  " * join(rpad.(r, widths), "  ")))
    line(first.(cols))
    foreach(line, cells)
    row("monitors", _monitor_kinds(x))
end
_monitor_kinds(x) = isempty(x.monitors) ? "-" : join((_kind(m) for m ∈ x.monitors), ", ")
Base.show(io::IO, d::Description) = print(io, "Description of a simulation (",
    haskey(d, :regions) ? "$(length(d.regions)) regions" : "$(length(d.fields)) fields", ")")
_kind(v::NamedTuple) = haskey(v, :type) ? v.type : nothing
_kind(v) = v === nothing ? nothing : string(v)
_range(v::Number) = @sprintf("%.4g", v)
_range(v::AbstractVector) = "(" * join(_range.(v), ", ") * ")"
_range(::Nothing) = "-"

# NEW SECTION. case.json

# written at the start of the first run when output is on (every rank builds it: reductions)
function _write_case!(sim)
    _output_on(sim) || return
    data = NamedTuple(describe(sim))
    _report_rank(sim) && open(io -> write_json(io, data), joinpath(sim.directory, "case.json"), "w")
end

# a fresh binding over the files of another run is refused unless overwrite=true or it restarts from them
function _check_overwrite(region, output, directory, restart, overwrite)
    (output === nothing || _restarts(restart, directory) || overwrite) && return
    found = is_root(region) ? _run_files(directory, _directory(output)) : String[]
    found = broadcast(region, found) # every rank stops
    isempty(found) || throw(ArgumentError("$(abspath(directory)) holds the files of another run ($(join(found, ", "))): " *
        "give another directory, overwrite=true to replace them, or restart= to continue that run"))
end

_run_files(directory, results) = [filter(f -> isfile(joinpath(directory, f)), ["log.txt", "case.json"]);
    (d = joinpath(directory, results); results != "." && isdir(d) && !isempty(readdir(d)) ? [results * "/"] : String[])]
# LatestCheckpoint() starts a new run when there is no checkpoint yet
_restarts(::Nothing, directory) = false
_restarts(::LatestCheckpoint, directory) = isfile(joinpath(directory, "checkpoints", "latest"))
_restarts(restart, directory) = true

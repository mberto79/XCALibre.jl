export Checkpoint, LatestCheckpoint

# NEW SECTION. Checkpoint and restart settings

"""
    Checkpoint(; every, keep=nothing)

Writes the state of the run (every field it carries, the clock, the log, the state of its
components) under `checkpoints/<step>/` of the case directory every `every` (`Iterations(n)`,
`TimeInterval(t)`, `AtIteration(n)`, `AtTime(t)` or `WallTime(...)`) and when the run ends;
`checkpoints/latest` names the last one. Fields are OpenFOAM binary files (ParaView opens
`checkpoints/XCALibre.foam`); the rest is in `uniform/xcalibre/`. A new run continues from one with
`restart = LatestCheckpoint()` or `restart = "checkpoints/<step>"`.
"""
struct Checkpoint{S,K}
    every::S
    keep::K
end
Checkpoint(; every, keep=nothing) = Checkpoint(every, keep)

"""
    LatestCheckpoint()

`restart = LatestCheckpoint()`: the run continues from the checkpoint `checkpoints/latest` names,
as if it had not stopped; without one it starts afresh.
"""
struct LatestCheckpoint end

# a checkpoint as the simulation keeps it
mutable struct Checkpointing{C<:Checkpoint}
    settings::C
    layout::Any # FoamLayout of the mesh, made at the first write or read
    last_step::Int
    last_wall::Float64
    mesh_written::Bool
end
_checkpointing(::Nothing) = nothing
_checkpointing(c::Checkpoint) = Checkpointing(c, nothing, -1, time(), false)

_every(c::Checkpoint) = c.every isa WallTime ? nothing : c.every

_check_restart(region, checkpoint, r::Union{Nothing,LatestCheckpoint,AbstractString,Real}) = r
_check_restart(region, checkpoint, r) = throw(ArgumentError("restart takes nothing, LatestCheckpoint(), a " *
    "checkpoint directory (\"checkpoints/<step>\") or an OpenFOAM output time (its directory or its time), got $r"))

_layout(sim) = _layout(sim.checkpoint, sim)
_layout(::Nothing, sim) = FoamLayout(_mesh(sim); ghosts=true)
function _layout(ck::Checkpointing, sim)
    ck.layout === nothing && (ck.layout = FoamLayout(_mesh(sim); ghosts=true))
    ck.layout
end

# NEW SECTION. Writing a checkpoint

const CHECKPOINT_DUE = 0x08

_wall_checkpoint_flag(::Nothing) = 0x00
_wall_checkpoint_flag(ck::Checkpointing) = ck.settings.every isa WallTime &&
    time() - ck.last_wall >= ck.settings.every.seconds ? CHECKPOINT_DUE : 0x00

function _checkpoint!(sim, flags)
    sim.checkpoint === nothing && return
    due = due!(sim.due.checkpoint, sim.clock)
    (due || flags & CHECKPOINT_DUE != 0) && write_checkpoint(sim)
    nothing
end

# the run ends: a run that can be resumed keeps its last step
function _final_checkpoint!(sim)
    ck = sim.checkpoint
    ck === nothing || sim.clock.taken == 0 || ck.last_step == sim.clock.step ||
        sim.status ∈ (:non_finite, :error, :diverged) || write_checkpoint(sim)
    nothing
end

"""
    write_checkpoint(sim)

Writes the state of `sim` now as `checkpoints/<step>/` of its case directory (`checkpoints/processor<r>/<step>/`
per rank on a distributed mesh) and names it in `checkpoints/latest`: every field of `state_fields` as an
OpenFOAM binary file, `run_state(sim)` in `uniform/xcalibre/state.toml` (state marked `BinaryState` beside it)
and a manifest of the mesh, the fields and the numerical settings. Each rank writes into a temporary
directory; once all have, the first renames them into place and updates `latest`.
"""
function write_checkpoint(@nospecialize(sim::Simulation))
    ck = sim.checkpoint
    c = sim.clock
    mine, parts = checkpoint_parts(_mesh(sim))
    root = joinpath(sim.directory, "checkpoints")
    name = string(c.step)
    _on_ranks(sim, "writing checkpoint $name") do
        base = mkpath(joinpath(root, mine))
        tmp = joinpath(base, ".$name.tmp")
        rm(tmp; force=true, recursive=true)
        meta = mkpath(joinpath(tmp, "uniform", "xcalibre"))
        layout = _layout(sim)
        fluxes = _fluxes(sim)
        info = map(state_fields(sim.region)) do (n, f)
            comps = map(Array, arrays(f))
            cell = _on_cells(f, layout)
            oriented = any(x -> x === f, fluxes)
            write_foam_field(joinpath(tmp, String(n)), comps, layout; cell, location=name, oriented)
            Dict("name" => String(n), "components" => length(comps), "type" => string(eltype(first(comps))),
                "location" => cell ? "cell" : "face", "oriented" => oriented)
        end
        bins = (dir=meta, n=Ref(0))
        open(io -> TOML.print(io, _toml(run_state(sim), bins)), joinpath(meta, "state.toml"), "w")
        open(io -> TOML.print(io, _manifest(sim, layout, info)), joinpath(meta, "manifest.toml"), "w")
        if ck === nothing || !ck.mesh_written
            write_foam_mesh(base, layout)
            _write_global_numbers(joinpath(base, "constant", "polyMesh"), _numbers(_mesh(sim)), layout)
            ck === nothing || (ck.mesh_written = true)
        end
    end
    keep = ck === nothing ? nothing : ck.settings.keep
    _on_ranks(() -> _report_rank(sim) && _commit(root, parts, name, keep, c.step), sim, "committing checkpoint $name")
    if ck !== nothing
        ck.last_step = c.step
        ck.last_wall = time()
    end
    joinpath(root, mine, name)
end

# the face flux (restart data `phi`) and its old levels: OpenFOAM reads them negated on the faces it orders reversed
function _fluxes(@nospecialize(sim))
    fluxes = Any[f for f ∈ (restart_field(sim.region, :phi),) if f isa AbstractField]
    foreach(((φ, o),) -> any(x -> x === φ, fluxes) && push!(fluxes, o), sim.region.old_levels)
    fluxes
end

# every part complete: renamed into place, then named in `latest`; a directory `latest` does not name is ignored
function _commit(root, parts, name, keep, step)
    for p ∈ parts
        dest = joinpath(root, p, name)
        rm(dest; force=true, recursive=true)
        mv(joinpath(root, p, ".$name.tmp"), dest)
    end
    touch(joinpath(root, "XCALibre.foam"))
    write(joinpath(root, ".latest.tmp"), name)
    mv(joinpath(root, ".latest.tmp"), joinpath(root, "latest"); force=true)
    foreach(p -> _prune(joinpath(root, p), keep, step), parts)
end

# NEW SECTION. Ranks: each writes and reads its part of a checkpoint

"""
    checkpoint_parts(mesh)

The directory of this rank's part of a checkpoint under `checkpoints/`, and those of all ranks: `""` on
one rank; `processor<r>` on a distributed mesh (OpenFOAM's decomposed case).
"""
checkpoint_parts(mesh) = ("", [""])

"""
    global_numbers(mesh)

`(; cells, faces, owned)`, the global number of each cell and face of this rank's part (host vectors) and the number of
cells it owns (numbered first), which a checkpoint records; `nothing` on one rank.
"""
global_numbers(mesh) = nothing

# global numbers of every rank count: on one rank the mesh's own
_numbers(mesh) = _numbers(global_numbers(mesh), mesh)
_numbers(g, mesh) = g
_numbers(::Nothing, mesh) = (cells=1:length(mesh.cells), faces=1:length(mesh.faces), owned=length(mesh.cells))

# cells from 0; faces from 1, signed by orientation, as OpenFOAM's procAddressing; faces only when numbered
function _write_global_numbers(dir, g, l)
    write_foam_labels(joinpath(dir, "cellProcAddressing"), g.cells .- 1, l)
    faces = g.faces[l.faces]
    all(>(0), faces) && write_foam_labels(joinpath(dir, "faceProcAddressing"), [l.flip[k] ? -f : f for (k, f) ∈ enumerate(faces)], l)
end

# `f()` on every rank: an error on one is an error on all, so no rank waits for one that failed
_on_ranks(f, sim::Simulation, what) = _on_ranks(f, _mesh(sim), what)
function _on_ranks(f, mesh, what)
    res, err = try
        f(), nothing
    catch e
        nothing, e
    end
    failed = combine_flags(mesh, UInt8(err !== nothing)) != 0
    err === nothing || throw(err)
    failed && error("$what failed on another rank")
    res
end

# the newest `keep` checkpoints up to `step` stay; later ones are of a run this one restarted before
_prune(root, ::Nothing, step) = nothing
function _prune(root, keep::Integer, step)
    steps = sort!(filter(!isnothing, tryparse.(Int, readdir(root))))
    kept = filter(<=(step), steps)
    foreach(s -> rm(joinpath(root, string(s)); recursive=true), [kept[1:end-min(keep, end)]; filter(>(step), steps)])
end

_on_cells(::Union{FaceScalarField,FaceVectorField}, l) = false
_on_cells(::AbstractField, l) = true
function _on_cells(t::Tuple, l)
    n = length(first(t))
    n == l.n_cells || n == length(l.faces) || throw(ArgumentError(
        "restart data of $n values is neither cell- nor face-sized; mark it as checkpoint_state (BinaryState)"))
    n == l.n_cells
end

# NEW SECTION. Manifest: what the checkpoint was written on

function _manifest(@nospecialize(sim), layout, fields)
    c = sim.clock
    Dict("version" => _version(), "julia" => string(VERSION), "ranks" => n_ranks(_mesh(sim)), "step" => c.step, "time" => Float64(c.time),
        "mesh" => _fingerprint(layout.host, global_numbers(_mesh(sim))), "fields" => fields, "numerics" => _numerics(sim),
        "owned_cells" => _numbers(_mesh(sim)).owned)
end

function _fingerprint(m, global_numbers)
    d = Dict("cells" => length(m.cell_volume), "faces" => length(m.face_area),
        "boundary_faces" => length(m.boundary_cellsID),
        "connectivity" => _hash(Iterators.flatten((Iterators.flatten(m.face_ownerCells), m.face_nodes))))
    global_numbers === nothing || (d["global_numbers"] = _hash(Iterators.flatten((global_numbers.cells, global_numbers.faces))))
    d
end

# FNV-1a: the same on every Julia version
function _hash(itr)
    h = 0xcbf29ce484222325
    for x ∈ itr
        h = (h ⊻ UInt64(x)) * 0x00000100000001b3
    end
    string(h; base=16)
end

# the numerical settings a restart may change, as text
function _numerics(@nospecialize(sim))
    n = sim.region.numerics
    d = Dict{String,String}("algorithm" => repr(sim.algorithm.params))
    for part ∈ (:schemes, :solvers)
        hasproperty(n, part) || continue
        p = getproperty(n, part)
        p isa NamedTuple ? foreach(((k, v),) -> d["$part.$k"] = repr(v), pairs(p)) : (d[String(part)] = repr(p))
    end
    d
end

# a checkpoint of this run's rank count: this rank's part is of this rank's mesh
function _check_mesh(sim, dir, manifest)
    mesh = _fingerprint(_layout(sim).host, global_numbers(_mesh(sim)))
    for k ∈ sort!(collect(keys(mesh)))
        get(manifest["mesh"], k, nothing) == mesh[k] || throw(ArgumentError("restart: the checkpoint $dir was " *
            "written on another mesh ($k: $(get(manifest["mesh"], k, "none")) there, $(mesh[k]) here)"))
    end
end

function _check_manifest(sim, dir, manifest, fields)
    written = Set(f["name"] for f ∈ manifest["fields"])
    julia = get(manifest, "julia", "unknown")
    julia == string(VERSION) || !any(endswith(".bin"), readdir(joinpath(dir, "uniform", "xcalibre"))) ||
        throw(ArgumentError("restart: the checkpoint $dir holds binary state written by Julia $julia, which " *
            "Julia $VERSION cannot read (Serialization); restart it with Julia $julia"))
    missing = [String(n) for (n, _) ∈ fields if String(n) ∉ written]
    isempty(missing) || throw(ArgumentError("restart: the checkpoint $dir lacks the field(s) $(join(missing, ", "))"))
    now = _numerics(sim)
    changed = sort!([k for k ∈ union(keys(now), keys(manifest["numerics"])) if get(now, k, nothing) != get(manifest["numerics"], k, nothing)])
    notes = ["restart from $dir: iteration $(manifest["step"]), time $(manifest["time"])"]
    manifest["version"] == _version() || push!(notes, "restart: written by XCALibre $(manifest["version"])")
    isempty(changed) || push!(notes, "restart: changed numerical settings: $(join(changed, ", "))")
    notes
end

# NEW SECTION. Restart: a checkpoint read into the restore path of snapshots

# what `restart` names: a Snapshot of `sim` (a checkpoint), an OutputRestart (OpenFOAM output) or nothing
function _restart_source(sim)
    sim.restart === nothing && return nothing
    mine, parts = checkpoint_parts(_mesh(sim))
    found = _on_ranks(sim, "restart") do
        _report_rank(sim) || return nothing
        name = _restart_name(sim.restart, sim, mine)
        name === nothing ? nothing : (name..., _written_parts(joinpath(sim.directory, first(name)), last(name), parts))
    end
    found = rank_broadcast(_mesh(sim), found, 1) # rank 0 alone reads `latest` and lists directories
    found === nothing && return nothing
    path, step, written = found
    root = joinpath(sim.directory, path)
    dir = joinpath(root, mine, step)
    here = _numbers(_mesh(sim))
    counts = written == parts ? nothing :
        (cells=allreduce(_mesh(sim), +, here.owned), faces=allreduce(_mesh(sim), max, maximum(here.faces; init=0)))
    _on_ranks(sim, "restart") do
        if written != parts
            _checkpoint_snapshot(sim, [joinpath(root, p, step) for p ∈ written], here, counts)
        elseif isfile(joinpath(dir, "uniform", "xcalibre", "manifest.toml"))
            _checkpoint_snapshot(sim, dir)
        elseif isfile(joinpath(dir, "uniform", "time"))
            OutputRestart(dir)
        else
            throw(ArgumentError("restart: $dir is neither a checkpoint (uniform/xcalibre/manifest.toml) nor " *
                "OpenFOAM output with uniform/time"))
        end
    end
end

# (directory, name) under the case directory; a rank's part goes between them
_restart_name(::LatestCheckpoint, sim, mine) = (latest = joinpath(sim.directory, "checkpoints", "latest");
    isfile(latest) ? ("checkpoints", String(strip(read(latest, String)))) : nothing)
_restart_name(dir::AbstractString, sim, mine) = (d = rstrip(normpath(dir), '/'); (dirname(d), basename(d)))
# an output time: a time directory of the OpenFOAM output, in the output's directory
function _restart_name(t::Real, sim, mine)
    results = _directory(something(sim.output, Output()))
    part = joinpath(sim.directory, results, mine)
    names = filter(d -> isapprox(something(tryparse(Float64, d), NaN), t; rtol=1e-6), isdir(part) ? readdir(part) : String[])
    isempty(names) && throw(ArgumentError("restart: no output time $t in $part"))
    (results, first(names))
end

# the parts checkpoint `step` under `root` was written in, as its manifest says; this run's for OpenFOAM output
function _written_parts(root, step, parts)
    for p ∈ (first(parts), "", "processor0")
        manifest = joinpath(root, p, step, "uniform", "xcalibre", "manifest.toml")
        isfile(manifest) || continue
        n = TOML.parsefile(manifest)["ranks"]
        return n == 1 ? [p] : ["processor$r" for r ∈ 0:n-1]
    end
    parts
end

_manifest_of(dir) = TOML.parsefile(joinpath(dir, "uniform", "xcalibre", "manifest.toml"))

# this rank's part of a checkpoint of this run's rank count
function _checkpoint_snapshot(@nospecialize(sim), dir::AbstractString)
    manifest = _manifest_of(dir)
    manifest["ranks"] == n_ranks(_mesh(sim)) || throw(ArgumentError("restart: the checkpoint $dir was " *
        "written on $(manifest["ranks"]) rank(s), this run has $(n_ranks(_mesh(sim)))"))
    _check_mesh(sim, dir, manifest)
    l = _layout(sim)
    _checkpoint_snapshot(sim, dir, manifest) do n, info
        read_foam_field(joinpath(dir, n), _FLOATS[info["type"]], info["components"], l; cell=info["location"] == "cell",
            oriented=get(info, "oriented", false))
    end
end

# a checkpoint of another rank count, in the parts `dirs`: each field gathered by global number (`here` this rank's,
# `counts` the run's cells and faces); the solvers start afresh on the new partition
function _checkpoint_snapshot(@nospecialize(sim), dirs::Vector, here, counts)
    all(>(0), here.faces) || throw(ArgumentError("restart: this mesh numbers its faces only on its ranks (a decomposed " *
        "OpenFOAM case), so it restarts only from a checkpoint of its own rank count"))
    parts = map(_part_numbers, dirs)
    written = (cells=sum(p -> p.owned, parts), faces=maximum(p -> maximum(abs, p.faces; init=0), parts))
    for k ∈ (:cells, :faces)
        written[k] == counts[k] || throw(ArgumentError("restart: the checkpoint $(first(dirs)) was written on another " *
            "mesh ($k: $(written[k]) there, $(counts[k]) here)"))
    end
    s = _checkpoint_snapshot(sim, first(dirs), _manifest_of(first(dirs)); solvers=false) do n, info
        cell = info["location"] == "cell"
        read_foam_parts(joinpath.(dirs, n), _FLOATS[info["type"]], info["components"], parts, cell ? here.cells : here.faces;
            cell, oriented=get(info, "oriented", false))
    end
    push!(sim.state.notes, "restart: written on $(length(dirs)) rank(s), fields gathered by global number; solvers set up afresh")
    s
end

# a part's global numbers, as its checkpoint wrote them
function _part_numbers(dir)
    pm = joinpath(dirname(dir), "constant", "polyMesh")
    owned = get(_manifest_of(dir), "owned_cells", nothing)
    files = joinpath.(pm, ("cellProcAddressing", "faceProcAddressing"))
    owned !== nothing && all(isfile, files) || throw(ArgumentError("restart: $(dirname(dir)) holds no global " *
        "numbers of its cells and faces, so the checkpoint restarts only on the rank count it was written on"))
    (cells=read_foam_labels(files[1]) .+ 1, faces=read_foam_labels(files[2]), owned)
end

# `read(name, info)` the component arrays of a field of the checkpoint; `solvers`, their state restored too
function _checkpoint_snapshot(read, @nospecialize(sim), dir, manifest; solvers=true)
    meta = joinpath(dir, "uniform", "xcalibre")
    fields = state_fields(sim.region)
    append!(sim.state.notes, _check_manifest(sim, dir, manifest, fields))
    info = Dict(f["name"] => f for f ∈ manifest["fields"])
    data = Pair{Symbol,Tuple}[n => _read_field(read, String(n), info[String(n)], f) for (n, f) ∈ fields]
    Snapshot(data, _state(sim, TOML.parsefile(joinpath(meta, "state.toml")), meta; solvers))
end

# NEW SECTION. Restart from OpenFOAM output: fields and loop position, no other state

# a time directory of Output(format=OpenFOAM()) output
struct OutputRestart
    dir::String
end

# of `fields` (`name => field` pairs), those the OpenFOAM time directory `dir` holds (on a decomposed mesh its rank's
# part): cell fields, ghosts exchanged, or face fields; the pairs read, the same on every rank. A polyMesh of the case
# beside `dir` must be this mesh
function read_fields!(mesh, dir, fields; cell)
    l = FoamLayout(mesh)
    read = _on_ranks(mesh, "reading $dir") do
        isdir(dir) || error("no directory $dir")
        pm = joinpath(dirname(rstrip(dir, '/')), "constant", "polyMesh")
        isdir(pm) && !_foam_mesh_matches(pm, l) && error("$pm is not the mesh of this simulation")
        read_foam_fields!(dir, fields, l; cell)
    end
    names = sort!([String(n) for (n, _) ∈ read])
    combine_flags(mesh, UInt8(rank_broadcast(mesh, names, 1) != names)) == 0 ||
        error("$dir: the ranks hold different fields")
    cell && foreach(((_, f),) -> exchange!(mesh, f), read)
    read
end

# the time directory `dir` of this rank's part
rank_part(mesh, dir) = (mine = first(checkpoint_parts(mesh)); d = rstrip(normpath(dir), '/');
    isempty(mine) ? d : joinpath(dirname(d), mine, basename(d)))

# read_fields! of an output time directory, with `(; step, time, dt)` of its uniform/time and `read`, the names read
function read_output!(mesh, dir, fields; cell)
    read = read_fields!(mesh, dir, fields; cell)
    cell && isempty(read) && error("restart: $dir holds none of the fields of this simulation")
    (; _on_ranks(() -> read_foam_time(dir), mesh, "restart")..., read=Set{Symbol}(first.(read)))
end

# before start!: the cell fields and the clock, without time history; the names read
function _put_fields!(sim, r::OutputRestart)
    t = read_output!(_mesh(sim), r.dir, state_fields(sim.region); cell=true)
    c = sim.clock
    c.step = t.step
    if sim.transient
        c.time, c.dt = t.time, t.dt
        ctrl = sim.algorithm.dt_control
        isnothing(ctrl) || restore_state!(ctrl, (; checkpoint_state(ctrl)..., dt=t.dt))
    end
    c.history = 0
    push!(sim.state.notes, "restart from $(r.dir) (OpenFOAM output): iteration $(t.step), time $(t.time)" *
        (sim.transient ? "; no time history, the first step is backward Euler" : ""))
    t.read
end

# after start!: the written face flux replaces the one start! built; schedules continue from the clock
function _resume!(sim, r::OutputRestart)
    _launched(() -> read_output!(_mesh(sim), r.dir, state_fields(sim.region); cell=false), sim)
    foreach(d -> d === nothing || (d.next = _due_after(d, sim.clock)), sim.due)
    foreach(s -> s.due.next = _due_after(s.due, sim.clock), sim.monitors)
end
_resume!(sim, s::Snapshot) = restore!(sim, s)
_resume!(sim, ::Nothing) = nothing

const _FLOATS = Dict("Float64" => Float64, "Float32" => Float32, "Float16" => Float16)
function _read_field(read, name, info, f)
    target = arrays(f)
    length(target) == info["components"] || throw(ArgumentError(
        "restart: $name has $(info["components"]) components, the field here $(length(target))"))
    Tuple(map((c, t) -> convert(Vector{eltype(t)}, c), read(name, info), target))
end

# run_state as written, in the types of this simulation's; schedules continue from the restored clock
function _state(@nospecialize(sim), raw, meta; solvers=true)
    t = run_state(sim)
    clock = _from(t.clock, _entry(raw, :clock), meta)
    due = map(d -> _due_after(d, clock), sim.due)
    ms = _entry(raw, :monitors)
    length(ms) == length(sim.monitors) || throw(ArgumentError(
        "restart: the checkpoint has $(length(ms)) monitor(s), this simulation $(length(sim.monitors))"))
    monitors = map((s, r, m) -> (; due=_due_after(s.due, clock), state=_from(m.state, _entry(r, :state), meta),
        series=_from(m.series, _entry(r, :series), meta)), sim.monitors, Tuple(ms), t.monitors)
    kept = solvers ? (:clock, :due, :monitors) : (:clock, :due, :monitors, :equations) # solver state belongs to a partition
    vals = (; (k => _from(t[k], _entry(raw, k), meta) for k ∈ keys(t) if k ∉ kept)...,
        (solvers ? (;) : (; t.equations))..., clock, due, monitors)
    NamedTuple{keys(t)}(map(k -> vals[k], keys(t)))
end

# the next due point after `clock`, as due! leaves it at a step; a point passed is not due again
_due_after(::Nothing, clock) = nothing
_due_after(d::Due{<:Union{Iterations,TimeInterval}}, clock) = _after(d.schedule, clock, d.origin)
_due_after(d::Due{<:Union{AtIteration,AtTime}}, clock) =
    _position(d.schedule, clock) >= d.next ? _after(d.schedule, clock, d.origin) : d.next

# NEW SECTION. State as TOML, in the types it had

_toml(@nospecialize(x::NamedTuple), b) = Dict(String(k) => _toml(v, b) for (k, v) ∈ pairs(x))
_toml(@nospecialize(x::Union{Tuple,AbstractVector}), b) = [_toml(v, b) for v ∈ x]
_toml(::Nothing, b) = Dict{String,Nothing}() # TOML has no null: an empty table
_toml(x::Union{Symbol,AbstractString}, b) = String(x)
_toml(x::Bool, b) = x
_toml(x::Integer, b) = Int64(x)
_toml(x::AbstractFloat, b) = Float64(x)
function _toml(x::BinaryState, b)
    name = "state_$(b.n[] += 1).bin"
    open(io -> write_binary(io, x[]), joinpath(b.dir, name), "w")
    name
end
_toml(x::History, b) = _toml(BinaryState(x[]), b)
_toml(x, b) = throw(ArgumentError("checkpoint_state holds a $(typeof(x)), which TOML cannot hold; " *
    "mark it BinaryState(x) to write it through the binary hook"))

_entry(d::AbstractDict, k::Symbol) = haskey(d, String(k)) ? d[String(k)] :
    throw(ArgumentError("restart: the checkpoint state has no entry $k"))

# `t`, the value of this simulation, gives the type of each entry
_from(@nospecialize(t::NamedTuple), d, meta) = NamedTuple{keys(t)}(map(k -> _from(t[k], _entry(d, k), meta), keys(t)))
function _from(@nospecialize(t::Tuple), d, meta)
    length(d) == length(t) || throw(ArgumentError("restart: the checkpoint state has $(length(d)) entries where this simulation has $(length(t))"))
    map((x, y) -> _from(x, y, meta), t, Tuple(d))
end
_from(t::AbstractVector, d, meta) = convert(typeof(t), [_typed(eltype(t), x) for x ∈ d])
_from(t::BinaryState, d, meta) = BinaryState(open(io -> read_binary(io, t[]), joinpath(meta, d)))
_from(t::History, d, meta) = _from(BinaryState(t.value), d, meta)[]
_from(::Nothing, d, meta) = d isa AbstractDict && isempty(d) ? nothing :
    throw(ArgumentError("restart: the checkpoint holds state ($d) where this simulation has none"))
_from(t, d, meta) = _typed(typeof(t), d)

_typed(::Type{T}, d) where T<:Number = T(d)
_typed(::Type{Symbol}, d) = Symbol(d)
_typed(::Type{T}, d) where T<:Tuple = ntuple(i -> _typed(fieldtype(T, i), d[i]), fieldcount(T))
_typed(::Type{NamedTuple{N,T}}, d) where {N,T} = NamedTuple{N}(ntuple(i -> _typed(fieldtype(T, i), d[String(N[i])]), length(N)))
_typed(::Type{Nothing}, d) = nothing
_typed(::Type{T}, d) where T = d isa T ? d : throw(ArgumentError("restart: cannot read a $T from the checkpoint state"))

# NEW SECTION. Series files back to a step

# file sizes at the end of a step: restore! and restart cut the series back to them
function _file_sizes(sim)
    size(p) = isfile(p) ? filesize(p) : 0
    dir = sim.directory
    (; log=size(joinpath(dir, "log.txt")), residuals=size(joinpath(dir, "residuals.csv")),
        monitors=map(s -> size(joinpath(dir, s.file)), sim.monitors))
end

function _cut_back!(sim, files)
    _report_rank(sim) || return
    st = sim.state
    dir = sim.directory
    _truncate!(joinpath(dir, "log.txt"), files.log, st.logio)
    _truncate!(joinpath(dir, "residuals.csv"), files.residuals, st.csvio) && files.residuals == 0 && empty!(st.csv_names)
    for (s, n) ∈ zip(sim.monitors, files.monitors)
        _truncate!(joinpath(dir, s.file), n, s.io) && n == 0 && s.io !== nothing && (close(s.io); s.io = nothing)
    end
    nothing
end

# a file back to `n` bytes; a stream open on it continues from there
function _truncate!(path, n, io)
    isfile(path) && filesize(path) > n || return false
    if io === nothing
        open(f -> truncate(f, n), path, "r+")
    else
        flush(io)
        truncate(io, n)
        seek(io, n)
    end
    true
end

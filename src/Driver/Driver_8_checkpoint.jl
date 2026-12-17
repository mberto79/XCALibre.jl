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

function _check_restart(region, checkpoint, r::Union{Nothing,LatestCheckpoint,AbstractString})
    is_distributed_mesh(region.domain) && (checkpoint !== nothing || r !== nothing) && throw(ArgumentError(
        "checkpoint= and restart= are not supported on a distributed mesh yet"))
    r
end
_check_restart(region, checkpoint, r) = throw(ArgumentError(
    "restart takes nothing, LatestCheckpoint() or a checkpoint directory (\"checkpoints/<step>\"), got $r"))

_layout(sim) = _layout(sim.checkpoint, sim)
_layout(::Nothing, sim) = FoamLayout(_mesh(sim))
function _layout(ck::Checkpointing, sim)
    ck.layout === nothing && (ck.layout = FoamLayout(_mesh(sim)))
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

Writes the state of `sim` now as `checkpoints/<step>/` of its case directory and names it in
`checkpoints/latest`: every field of `state_fields` as an OpenFOAM binary file, `run_state(sim)` in
`uniform/xcalibre/state.toml` (state marked `BinaryState` beside it) and a manifest of the mesh, the
fields and the numerical settings. The directory is renamed into place once complete.
"""
function write_checkpoint(sim::Simulation)
    ck = sim.checkpoint
    c = sim.clock
    root = mkpath(joinpath(sim.directory, "checkpoints"))
    name = string(c.step)
    tmp = joinpath(root, ".$name.tmp")
    rm(tmp; force=true, recursive=true)
    meta = mkpath(joinpath(tmp, "uniform", "xcalibre"))
    layout = _layout(sim)
    fields = state_fields(sim.region)
    info = map(fields) do (n, f)
        comps = map(Array, _components(f))
        cell = _on_cells(f, layout)
        write_foam_field(joinpath(tmp, String(n)), comps, layout; cell, location=name)
        Dict("name" => String(n), "components" => length(comps), "type" => string(eltype(first(comps))),
            "location" => cell ? "cell" : "face")
    end
    bins = (dir=meta, n=Ref(0))
    open(io -> TOML.print(io, _toml(run_state(sim), bins)), joinpath(meta, "state.toml"), "w")
    open(io -> TOML.print(io, _manifest(sim, layout, info)), joinpath(meta, "manifest.toml"), "w")
    if ck === nothing || !ck.mesh_written
        write_foam_mesh(root, layout)
        touch(joinpath(root, "XCALibre.foam"))
        ck === nothing || (ck.mesh_written = true)
    end
    dest = joinpath(root, name)
    rm(dest; force=true, recursive=true)
    mv(tmp, dest)
    write(joinpath(root, ".latest.tmp"), name)
    mv(joinpath(root, ".latest.tmp"), joinpath(root, "latest"); force=true)
    if ck !== nothing
        ck.last_step = c.step
        ck.last_wall = time()
        _prune(root, ck.settings.keep, c.step)
    end
    dest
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

function _manifest(sim, layout, fields)
    c = sim.clock
    Dict("version" => _version(), "julia" => string(VERSION), "ranks" => n_ranks(_mesh(sim)), "step" => c.step, "time" => Float64(c.time),
        "mesh" => _fingerprint(layout.host), "fields" => fields, "numerics" => _numerics(sim))
end

function _fingerprint(m)
    h = 0xcbf29ce484222325 # FNV-1a over the face connectivity: the same on every Julia version
    for x ∈ Iterators.flatten((Iterators.flatten(m.face_ownerCells), m.face_nodes))
        h = (h ⊻ UInt64(x)) * 0x00000100000001b3
    end
    Dict("cells" => length(m.cell_volume), "faces" => length(m.face_area),
        "boundary_faces" => length(m.boundary_cellsID), "connectivity" => string(h; base=16))
end

# the numerical settings a restart may change, as text
function _numerics(sim)
    n = sim.region.numerics
    d = Dict{String,String}("algorithm" => repr(sim.algorithm.params))
    for part ∈ (:schemes, :solvers)
        hasproperty(n, part) || continue
        p = getproperty(n, part)
        p isa NamedTuple ? foreach(((k, v),) -> d["$part.$k"] = repr(v), pairs(p)) : (d[String(part)] = repr(p))
    end
    d
end

function _check_manifest(sim, dir, manifest, fields)
    mesh = _fingerprint(_layout(sim).host)
    for k ∈ ("cells", "faces", "boundary_faces", "connectivity")
        manifest["mesh"][k] == mesh[k] || throw(ArgumentError("restart: the checkpoint $dir was written on " *
            "another mesh ($k: $(manifest["mesh"][k]) there, $(mesh[k]) here)"))
    end
    manifest["ranks"] == n_ranks(_mesh(sim)) || throw(ArgumentError("restart: the checkpoint $dir was " *
        "written on $(manifest["ranks"]) rank(s), this run has $(n_ranks(_mesh(sim)))"))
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

# the checkpoint `restart` names, as a Snapshot of `sim`; nothing without one
function _restart_snapshot(sim)
    dir = _restart_dir(sim.restart, sim)
    dir === nothing && return nothing
    meta = joinpath(dir, "uniform", "xcalibre")
    manifest = TOML.parsefile(joinpath(meta, "manifest.toml"))
    fields = state_fields(sim.region)
    append!(sim.state.notes, _check_manifest(sim, dir, manifest, fields))
    layout = _layout(sim)
    info = Dict(f["name"] => f for f ∈ manifest["fields"])
    data = Pair{Symbol,Tuple}[n => _read_field(joinpath(dir, String(n)), info[String(n)], f, layout) for (n, f) ∈ fields]
    Snapshot(data, _state(sim, TOML.parsefile(joinpath(meta, "state.toml")), meta))
end

_restart_dir(::Nothing, sim) = nothing
function _restart_dir(::LatestCheckpoint, sim)
    root = joinpath(sim.directory, "checkpoints")
    latest = joinpath(root, "latest")
    isfile(latest) ? joinpath(root, strip(read(latest, String))) : nothing
end
function _restart_dir(dir::AbstractString, sim)
    d = joinpath(sim.directory, dir)
    isfile(joinpath(d, "uniform", "xcalibre", "manifest.toml")) || throw(ArgumentError(
        "restart: $d is not a checkpoint (it has no uniform/xcalibre/manifest.toml)"))
    d
end

const _FLOATS = Dict("Float64" => Float64, "Float32" => Float32, "Float16" => Float16)
function _read_field(path, info, f, layout)
    target = _components(f)
    length(target) == info["components"] || throw(ArgumentError(
        "restart: $path has $(info["components"]) components, the field here $(length(target))"))
    comps = read_foam_field(path, _FLOATS[info["type"]], info["components"], layout; cell=info["location"] == "cell")
    Tuple(map((c, t) -> convert(Vector{eltype(t)}, c), comps, target))
end

# run_state as written, in the types of this simulation's; schedules continue from the restored clock
function _state(sim, raw, meta)
    t = run_state(sim)
    clock = _from(t.clock, _entry(raw, :clock), meta)
    due = map(d -> _due_after(d, clock), sim.due)
    ms = _entry(raw, :monitors)
    length(ms) == length(sim.monitors) || throw(ArgumentError(
        "restart: the checkpoint has $(length(ms)) monitor(s), this simulation $(length(sim.monitors))"))
    monitors = map((s, r, m) -> (; due=_due_after(s.due, clock), state=_from(m.state, _entry(r, :state), meta)),
        sim.monitors, Tuple(ms), t.monitors)
    vals = (; (k => _from(t[k], _entry(raw, k), meta) for k ∈ keys(t) if k ∉ (:clock, :due, :monitors))...,
        clock, due, monitors)
    NamedTuple{keys(t)}(map(k -> vals[k], keys(t)))
end

# the next due point after `clock`, as due! leaves it at a step; a point passed is not due again
_due_after(::Nothing, clock) = nothing
_due_after(d::Due{<:Union{Iterations,TimeInterval}}, clock) = _after(d.schedule, clock, d.origin)
_due_after(d::Due{<:Union{AtIteration,AtTime}}, clock) =
    _position(d.schedule, clock) >= d.next ? _after(d.schedule, clock, d.origin) : d.next

# NEW SECTION. State as TOML, in the types it had

_toml(x::NamedTuple, b) = Dict(String(k) => _toml(v, b) for (k, v) ∈ pairs(x))
_toml(x::Union{Tuple,AbstractVector}, b) = [_toml(v, b) for v ∈ x]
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
_from(t::NamedTuple, d, meta) = NamedTuple{keys(t)}(map(k -> _from(t[k], _entry(d, k), meta), keys(t)))
function _from(t::Tuple, d, meta)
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

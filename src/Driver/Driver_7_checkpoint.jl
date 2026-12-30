export Checkpoint, LatestCheckpoint

# NEW SECTION. Checkpoint and restart settings

"""
    Checkpoint(; every, keep=nothing)

Writes the state of the run (every field it carries, the clock, the log, the state of its
components) under `checkpoints/<step>/` of the case directory every `every` (`Iterations(n)`,
`TimeInterval(t)`, `AtIteration(n)`, `AtTime(t)` or `WallTime(...)`) and when the run ends;
`checkpoints/latest` names the last one. Fields are OpenFOAM binary files (ParaView opens
`checkpoints/XCALibre.foam`), in a folder per region with several; the rest is in `uniform/xcalibre/`. A new run continues from one with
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
    layouts::Vector{FoamLayout} # of each region's mesh, made at the first write or read
    last_step::Int
    last_wall::Float64
    mesh_written::Bool
end
_checkpointing(::Nothing) = nothing
_checkpointing(c::Checkpoint) = Checkpointing(c, FoamLayout[], -1, time(), false)

_every(c::Checkpoint) = c.every isa WallTime ? nothing : c.every

_check_restart(r::Union{Nothing,LatestCheckpoint,AbstractString,Real}) = r
_check_restart(r) = throw(ArgumentError("restart takes nothing, LatestCheckpoint(), a " *
    "checkpoint directory (\"checkpoints/<step>\") or an OpenFOAM output time (its directory or its time), got $r"))

_layouts(sim) = _layouts(sim.checkpoint, sim)
_layouts(::Nothing, sim) = FoamLayout[FoamLayout(mesh(r.region); ghosts=true, region=_folder(sim, r)) for r ∈ sim.runs]
_layouts(ck::Checkpointing, sim) = isempty(ck.layouts) ? append!(ck.layouts, _layouts(nothing, sim)) : ck.layouts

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
    ck === nothing || sim.state.taken == 0 || ck.last_step == sim.clock.step ||
        sim.status ∈ (:non_finite, :error, :diverged) || write_checkpoint(sim)
    nothing
end

"""
    write_checkpoint(sim)

Writes the state of `sim` now as `checkpoints/<step>/` of its case directory (`checkpoints/processor<r>/<step>/`
per rank on a distributed mesh) and names it in `checkpoints/latest`: every field of `state_fields` as an
OpenFOAM binary file, `run_state(sim)` in `uniform/xcalibre/state.toml` (state marked `BinaryState` beside it)
and a manifest of each region's mesh, fields and numerical settings. Each rank writes into a temporary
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
        layouts = _layouts(sim)
        info = map((r, l) -> _write_region(tmp, name, r.region, l), sim.runs, layouts)
        bins = (dir=meta, n=Ref(0))
        open(io -> TOML.print(io, _toml(run_state(sim), bins)), joinpath(meta, "state.toml"), "w")
        open(io -> TOML.print(io, _manifest(sim, layouts, info)), joinpath(meta, "manifest.toml"), "w")
        if ck === nothing || !ck.mesh_written
            for (r, l) ∈ zip(sim.runs, layouts)
                write_foam_mesh(base, l)
                _write_global_numbers(joinpath(base, polymesh_dir(l)), _numbers(mesh(r.region)), l)
            end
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

# the state fields of a region in its folder of the time directory `dir`; the entry of each in the manifest
function _write_region(dir, name, region, layout)
    fluxes = oriented_fields(region) # negated on the faces OpenFOAM orders reversed
    path = mkpath(region_dir(layout, dir))
    map(state_fields(region)) do (n, f)
        comps = map(Array, arrays(f))
        cell = _on_cells(f, layout)
        oriented = any(x -> x === f, fluxes)
        write_foam_field(joinpath(path, String(n)), comps, layout; cell, location=region_dir(layout, name), oriented)
        Dict("name" => String(n), "components" => length(comps), "type" => string(eltype(first(comps))),
            "location" => cell ? "cell" : "face", "oriented" => oriented)
    end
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

# (; cells, faces, owned): global numbers of this rank's cells (owned first) and faces, host vectors; nothing on one rank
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

function _manifest(@nospecialize(sim), layouts, fields)
    c = sim.clock
    regions = map(sim.runs, layouts, fields) do r, l, info
        m = mesh(r.region)
        String(r.region.name) => Dict("mesh" => _fingerprint(l.host, global_numbers(m)), "fields" => info, "numerics" => _numerics(r),
            "owned_cells" => _numbers(m).owned)
    end
    Dict("version" => _version(), "julia" => string(VERSION), "ranks" => n_ranks(_mesh(sim)), "step" => c.step, "time" => Float64(c.time),
        "regions" => Dict(regions))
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
function _numerics(@nospecialize(r))
    n = r.region.numerics
    d = Dict{String,String}("algorithm" => repr(r.algorithm.params))
    for p ∈ (:schemes, :solvers) # a region of one's own may hold other numerics
        entries = hasproperty(n, p) ? given(getproperty(n, p)) : nothing
        entries isa NamedTuple && foreach(((k, v),) -> d["$p.$k"] = repr(v), pairs(entries))
    end
    d
end

# whether each equation of `r` has the solver settings it was written with; the state of another solver is not its own
function _same_solvers(@nospecialize(r), written)
    settings(d, name) = get(d, "solvers.$name", get(d, "solvers.default", nothing))
    now, then = _numerics(r), written["numerics"]
    map(e -> !hasproperty(e, :name) || settings(now, e.name) == settings(then, e.name), Tuple(r.region.equations))
end

# a checkpoint of this run's rank count: this rank's part is of this rank's mesh
function _check_mesh(region, layout, dir, written)
    here = _fingerprint(layout.host, global_numbers(mesh(region)))
    for k ∈ sort!(collect(keys(here)))
        get(written["mesh"], k, nothing) == here[k] || throw(ArgumentError("restart: the checkpoint $dir was " *
            "written on another mesh ($k: $(get(written["mesh"], k, "none")) there, $(here[k]) here)"))
    end
end

# the entries of the regions of `sim` in a manifest, in its order
function _written_regions(sim, dir, manifest)
    here, there = [String(r.region.name) for r ∈ sim.runs], collect(keys(manifest["regions"]))
    issetequal(here, there) || throw(ArgumentError("restart: the checkpoint $dir holds the region(s) $(join(sort!(there), ", ")), " *
        "this simulation $(join(here, ", "))"))
    [manifest["regions"][n] for n ∈ here]
end

function _check_manifest(sim, dir, manifest)
    julia = get(manifest, "julia", "unknown")
    julia == string(VERSION) || !any(endswith(".bin"), readdir(joinpath(dir, "uniform", "xcalibre"))) ||
        throw(ArgumentError("restart: the checkpoint $dir holds binary state written by Julia $julia, which " *
            "Julia $VERSION cannot read (Serialization); restart it with Julia $julia"))
    notes = ["restart from $dir: iteration $(manifest["step"]), time $(manifest["time"])"]
    manifest["version"] == _version() || push!(notes, "restart: written by XCALibre $(manifest["version"])")
    for (r, written) ∈ zip(sim.runs, _written_regions(sim, dir, manifest))
        names = Set(f["name"] for f ∈ written["fields"])
        missing = [String(_logged(sim, r, n)) for (n, _) ∈ state_fields(r.region) if String(n) ∉ names]
        isempty(missing) || throw(ArgumentError("restart: the checkpoint $dir lacks the field(s) $(join(missing, ", "))"))
        now, then = _numerics(r), written["numerics"]
        changed = sort!([String(_logged(sim, r, k)) for k ∈ union(keys(now), keys(then)) if get(now, k, nothing) != get(then, k, nothing)])
        isempty(changed) || push!(notes, "restart: changed numerical settings: $(join(changed, ", "))")
    end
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
    here = [_numbers(mesh(r.region)) for r ∈ sim.runs]
    counts = written == parts ? nothing :
        [(cells=allreduce(_mesh(sim), +, h.owned), faces=allreduce(_mesh(sim), max, maximum(h.faces; init=0))) for h ∈ here]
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
    layouts = _layouts(sim)
    foreach((r, l, written) -> _check_mesh(r.region, l, dir, written), sim.runs, layouts, _written_regions(sim, dir, manifest))
    _checkpoint_snapshot(sim, dir, manifest) do i, n, info
        l = layouts[i]
        read_foam_field(joinpath(dir, l.region, n), _FLOATS[info["type"]], info["components"], l; cell=info["location"] == "cell",
            oriented=get(info, "oriented", false))
    end
end

# a checkpoint of another rank count in parts `dirs`, gathered by global number; the solvers start afresh
function _checkpoint_snapshot(@nospecialize(sim), dirs::Vector, here, counts)
    all(h -> all(>(0), h.faces), here) || throw(ArgumentError("restart: this mesh numbers its faces only on its ranks (a decomposed " *
        "OpenFOAM case), so it restarts only from a checkpoint of its own rank count"))
    parts = [map(d -> _part_numbers(d, String(r.region.name), _folder(sim, r)), dirs) for r ∈ sim.runs]
    for (ps, count) ∈ zip(parts, counts)
        written = (cells=sum(p -> p.owned, ps), faces=maximum(p -> maximum(abs, p.faces; init=0), ps))
        for k ∈ (:cells, :faces)
            written[k] == count[k] || throw(ArgumentError("restart: the checkpoint $(first(dirs)) was written on another " *
                "mesh ($k: $(written[k]) there, $(count[k]) here)"))
        end
    end
    s = _checkpoint_snapshot(sim, first(dirs), _manifest_of(first(dirs)); solvers=false) do i, n, info
        cell = info["location"] == "cell"
        read_foam_parts(joinpath.(dirs, _folder(sim, sim.runs[i]), n), _FLOATS[info["type"]], info["components"], parts[i],
            cell ? here[i].cells : here[i].faces; cell, oriented=get(info, "oriented", false))
    end
    push!(sim.state.notes, "restart: written on $(length(dirs)) rank(s), fields gathered by global number; solvers set up afresh")
    s
end

# the global numbers of region `name`'s part, as its checkpoint wrote them
function _part_numbers(dir, name, folder)
    pm = joinpath(dirname(dir), "constant", folder, "polyMesh")
    owned = get(get(_manifest_of(dir)["regions"], name, Dict{String,Int}()), "owned_cells", nothing)
    files = joinpath.(pm, ("cellProcAddressing", "faceProcAddressing"))
    owned !== nothing && all(isfile, files) || throw(ArgumentError("restart: $(dirname(dir)) holds no global " *
        "numbers of its cells and faces, so the checkpoint restarts only on the rank count it was written on"))
    (cells=read_foam_labels(files[1]) .+ 1, faces=read_foam_labels(files[2]), owned)
end

# `read(i, name, info)` the component arrays of a field of the i-th region in the checkpoint; `solvers`, their state
# restored too
function _checkpoint_snapshot(read, @nospecialize(sim), dir, manifest; solvers=true)
    meta = joinpath(dir, "uniform", "xcalibre")
    append!(sim.state.notes, _check_manifest(sim, dir, manifest))
    regions = _written_regions(sim, dir, manifest)
    data = map(enumerate(regions)) do (i, written)
        info = Dict(f["name"] => f for f ∈ written["fields"])
        Pair{Symbol,Tuple}[n => _read_field((name, x) -> read(i, name, x), String(n), info[String(n)], f) for (n, f) ∈ state_fields(sim.runs[i].region)]
    end
    kept = [solvers .&& _same_solvers(r, w) for (r, w) ∈ zip(sim.runs, regions)]
    Snapshot(data, _state(sim, TOML.parsefile(joinpath(meta, "state.toml")), meta; solvers, kept))
end

# NEW SECTION. Restart from OpenFOAM output: fields and loop position, no other state

# a time directory of Output(format=OpenFOAM()) output
struct OutputRestart
    dir::String
end

# of `fields` (`name => field` pairs), those the OpenFOAM time directory `dir` holds (on a decomposed mesh its rank's
# part): cell fields, ghosts exchanged, or face fields; the pairs read, the same on every rank. A polyMesh of the case
# beside `dir` must be this mesh; `region`, its folder in a case of several
function read_fields!(mesh, dir, fields; cell, region="")
    l = FoamLayout(mesh; region)
    read = _on_ranks(mesh, "reading $dir") do
        isdir(dir) || error("no directory $dir")
        pm = joinpath(dirname(rstrip(dir, '/')), polymesh_dir(l))
        isdir(pm) && !_foam_mesh_matches(pm, l) && error("$pm is not the mesh of this simulation")
        read_foam_fields!(joinpath(dir, region), fields, l; cell)
    end
    names = sort!([String(n) for (n, _) ∈ read])
    combine_flags(mesh, UInt8(rank_broadcast(mesh, names, 1) != names)) == 0 ||
        error("$dir: the ranks hold different fields")
    cell && foreach(((_, f),) -> exchange!(mesh, f), read)
    read
end

# the folder of region `name` in the time directory `dir`, none in the output of a one-region run
region_folder(dir, name) = isdir(joinpath(dir, String(name))) ? String(name) : ""

# the time directory `dir` of this rank's part
rank_part(mesh, dir) = (mine = first(checkpoint_parts(mesh)); d = rstrip(normpath(dir), '/');
    isempty(mine) ? d : joinpath(dirname(d), mine, basename(d)))

# read_fields! of an output time directory, with `(; step, time, dt)` of its uniform/time and `read`, the names read
function read_output!(mesh, dir, fields; cell, region="")
    read = read_fields!(mesh, dir, fields; cell, region)
    cell && isempty(read) && error("restart: $(joinpath(dir, region)) holds none of the fields of this simulation")
    (; _on_ranks(() -> read_foam_time(dir), mesh, "restart")..., read=Set{Symbol}(first.(read)))
end
_read_regions!(sim, dir; cell) = [_launched(() -> read_output!(mesh(r.region), dir, state_fields(r.region); cell, region=_folder(sim, r)), r) for r ∈ sim.runs]

# before start!: the cell fields and the clock, without time history; the names read
function _put_fields!(sim, r::OutputRestart)
    ts = _read_regions!(sim, r.dir; cell=true)
    t = first(ts)
    c = sim.clock
    c.step = t.step
    if transient(sim)
        c.time, c.dt = t.time, t.dt
        for q ∈ sim.runs
            ctrl = q.algorithm.dt_control
            isnothing(ctrl) || restore_state!(ctrl, (; checkpoint_state(ctrl)..., dt=t.dt))
        end
    end
    c.history = 0
    push!(sim.state.notes, "restart from $(r.dir) (OpenFOAM output): iteration $(t.step), time $(t.time)" *
        (transient(sim) ? "; no time history, the first step is that of a new run" : ""))
    [x.read for x ∈ ts]
end

# after start!: the written face flux replaces the one start! built; schedules continue from the clock
function _resume!(sim, r::OutputRestart)
    _read_regions!(sim, r.dir; cell=false)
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

# run_state as written, in the types of this simulation's; schedules continue from the restored clock; `kept`, by region the
# equations whose solver takes the state written
function _state(@nospecialize(sim), raw, meta; solvers, kept)
    t = run_state(sim)
    here, there = keys(t.components), keys(get(raw, "components", (;)))
    issetequal(String.(here), there) || throw(ArgumentError("restart: the checkpoint holds the components $(join(there, ", ")), " *
        "this simulation $(join(here, ", "))"))
    clock = _from(t.clock, _entry(raw, :clock), meta)
    due = map(d -> _due_after(d, clock), sim.due)
    ms = _entry(raw, :monitors)
    length(ms) == length(sim.monitors) || throw(ArgumentError(
        "restart: the checkpoint has $(length(ms)) monitor(s), this simulation $(length(sim.monitors))"))
    monitors = map((s, r, m) -> (; due=_due_after(s.due, clock), state=_from(m.state, _entry(r, :state), meta),
        series=_from(m.series, _entry(r, :series), meta)), sim.monitors, Tuple(ms), t.monitors)
    # solver state and the values an interface received belong to a partition
    written(s, d) = NamedTuple{keys(s)}(map(k -> k ∈ (:received, :fresh) && !solvers ? s[k] : _from(s[k], _entry(d, k), meta), keys(s)))
    named(k, ts=t[k]) = NamedTuple{keys(ts)}(map(n -> written(ts[n], _entry(_entry(raw, k), n)), keys(ts)))
    regions = NamedTuple{keys(t.regions)}(map((s, k) -> (; s..., equations=map((e, keep) -> keep ? e : AsNew(e), s.equations, k)),
        values(t.regions), Tuple(kept)))
    (; status=_from(t.status, _entry(raw, :status), meta), clock, due, monitors, regions=named(:regions, regions),
        interfaces=named(:interfaces), components=named(:components), files=_from(t.files, _entry(raw, :files), meta))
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

# an entry of this simulation that keeps its value, whatever was written
struct AsNew{T}
    value::T
end
_from(t::AsNew, d, meta) = t.value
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
    (; log=size(joinpath(dir, "log.txt")), residuals=(; (r.region.name => size(_residuals_file(sim, r)) for r ∈ sim.runs)...),
        monitors=map(s -> size(joinpath(dir, s.file)), sim.monitors))
end

function _cut_back!(sim, files)
    _report_rank(sim) || return
    st = sim.state
    dir = sim.directory
    _truncate!(joinpath(dir, "log.txt"), files.log, st.logio)
    foreach((r, n) -> _truncate!(_residuals_file(sim, r), n, r.csvio) && n == 0 && empty!(r.csv_names), sim.runs, files.residuals)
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

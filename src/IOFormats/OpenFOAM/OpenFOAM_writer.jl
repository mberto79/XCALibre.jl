
# zones list faces or points by number, so a renumbered mesh invalidates them; cellZones are the mesh's cell groups
function _warn_stale_zones(polyMeshDir)
    for name ∈ ("faceZones", "pointZones")
        file = joinpath(polyMeshDir, name)
        isfile(file) && something(_foam_declared_count(file), 0) > 0 &&
            @warn "$file refers to the previous numbering of the mesh and is no longer valid."
    end
end

# the distributed writer only writes processor dirs whose cellProcAddressing indexes the partitioned
# mesh, so the case polyMesh must be rewritten in that mesh's order when it is partitioned
function _sync_polyMesh_order(mesh::Mesh3; dir="constant/polyMesh")
    all(name -> isfile(joinpath(dir, name)), ("points", "faces", "owner", "neighbour", "boundary")) || return nothing
    l = FoamLayout(mesh)
    isnothing(_polyMesh_mismatch(dir, mesh)) && !_foam_mesh_matches(dir, l) || return nothing
    @info "Rewriting $dir in the cell order of the reordered mesh."
    _warn_stale_zones(dir)
    write_foam_mesh(dirname(dirname(dir)), l)
end
_sync_polyMesh_order(mesh; dir="constant/polyMesh") = nothing

# `mesh` in the polyMesh of `region` (binary, upper-triangular face order) unless the polyMesh there already is this mesh, and
# an empty XCALibre.foam for ParaView; the writer of the time directories
function initialise_writer(::OpenFOAM, mesh::AbstractMesh, region="")
    touch("XCALibre.foam")
    l = FoamLayout(mesh; region)
    dir = polymesh_dir(l)
    _foam_mesh_matches(dir, l) && return FoamWriter(l)
    isdir(dir) && (@warn "Replacing $dir, which is not the simulation mesh."; _warn_stale_zones(dir))
    write_foam_mesh(".", l)
    FoamWriter(l)
end

# time is nothing in a steady run: its directories are named by iteration
foam_time_directory(iteration, ::Nothing) = @sprintf "%i" iteration
foam_time_directory(iteration, time) = @sprintf "%.8f" time

# fields in the time directory; post-processed fields (suffix "") with the patch types of p or U; the attached flux as
# phi and the clock in uniform/time, so the output is a restart source
function write_results(iteration, time, mesh, w::FoamWriter, BCs, args...; suffix=nothing)
    l = w.layout
    timedir = region_dir(l, foam_time_directory(iteration, time))
    path = mkpath(joinpath(w.dir, timedir))
    cells, points = by_location(args)
    foreach(a -> write_foam_point_field(joinpath(path, a[1]), _host_parts(a[2]), l; location=timedir, units=_written_units(a)), points)
    for a ∈ cells
        label, f = a[1], a[2]
        bcs = suffix == "" ? _postprocess_bcs(BCs, label, f) : _field_bcs(BCs, label)
        write_foam_field(joinpath(path, label), _host_parts(f), l; location=timedir, units=_written_units(a),
            entry=(p, _) -> _bc_entry(bcs, p))
    end
    suffix == "" && return nothing
    w.flux[] === nothing || write_foam_field(joinpath(path, "phi"), _host_parts(w.flux[].field), l; cell=false,
        location=timedir, units=w.flux[].units, oriented=true)
    w.clock[] === nothing || _write_uniform_time(w.dir, foam_time_directory(iteration, time), iteration, time, w.clock[].dt)
    nothing
end

postprocess_suffix(::FoamWriter) = ""

# fields of the same name on several patches share one file: zero in the cells, their values on their patches, as
# OpenFOAM's yPlus function object writes its field
function write_patch_values(iteration, time, mesh, w::FoamWriter, args...)
    _, _, patches = by_location(args)
    isempty(patches) && return nothing
    timedir = region_dir(w.layout, foam_time_directory(iteration, time))
    path = mkpath(joinpath(w.dir, timedir))
    for name ∈ unique(first.(patches))
        group = [a for a ∈ patches if a[1] == name]
        on_patch = Dict{String,Tuple{Vector{Float64}}}(String(location(a[2]).patch) => (Float64.(Array(a[2].values)),) for a ∈ group)
        write_foam_field(joinpath(path, name), (zeros(w.layout.n_cells),), w.layout; location=timedir,
            units=_written_units(first(group)), entry=(p, _) -> (type="calculated", body=""), on_patch)
    end
end

_host_parts(f) = map(c -> Float64.(Array(c.values)), Fields.parts(f))

# the loop position a restart resumes from, in OpenFOAM's own uniform/time dictionary
function _write_uniform_time(dir, timedir, iteration, time, dt)
    open(joinpath(mkpath(joinpath(dir, timedir, "uniform")), "time"), "w") do io
        write(io, _foam_header("dictionary", "$timedir/uniform", "time"; binary=false))
        println(io, @sprintf("value           %.17g;", something(time, iteration)))
        println(io, "name            \"$timedir\";")
        println(io, "index           $iteration;")
        println(io, @sprintf("deltaT          %.17g;", dt))
    end
end

# NEW SECTION: patch entries

# A field without boundary conditions of its own (density, MeshWave wall distance) is written zero-gradient
_field_bcs(BCs, label) = hasproperty(BCs, Symbol(label)) ? getproperty(BCs, Symbol(label)) : ()

# post-processed fields take the patch types of p (scalars) or U (vectors), tensors zero-gradient
function _postprocess_bcs(BCs, label, field)
    name = field isa ScalarField ? :p : field isa VectorField ? :U : nothing
    !isnothing(name) && hasproperty(BCs, name) ? getproperty(BCs, name) : _field_bcs(BCs, label)
end

# a patch's type and body from its condition (OpenFOAM patch type); a patch without a condition carries its values
function _bc_entry(bcs, p)
    i = findfirst(bc -> patch_index(bc) == p.index, bcs)
    isnothing(i) && return (type="zeroGradient", body="")
    t = foam_patch_type(bcs[i])
    (type=String(t), body=_foam_values(Val(t), bcs[i]))
end
_foam_values(::Val{:fixedValue}, BC) = "\t\tvalue uniform $(_foam_value(BC.value));\n"
_foam_values(::Val{:inletOutlet}, BC) = (v = _foam_value(BC.value); "\t\tinletValue uniform $v;\n\t\tvalue uniform $v;\n")
_foam_values(type, BC) = ""
_foam_value(v::Number) = string(v)
_foam_value(v::SVector) = "($(v[1]) $(v[2]) $(v[3]))"

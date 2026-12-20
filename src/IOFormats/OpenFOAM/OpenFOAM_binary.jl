# NEW SECTION. OpenFOAM binary files

_foam_header(class, location, object; binary=true, label=32, scalar=64, note=nothing) = """
FoamFile
{
    version     2.0;
    format      $(binary ? "binary" : "ascii");$(binary ? "\n    arch        \"LSB;label=$label;scalar=$scalar\";" : "")
    class       $class;$(isnothing(note) ? "" : "\n    note        \"$note\";")
    location    "$location";
    object      $object;
}
"""

# OpenFOAM's binary list: count, then the raw little-endian values between parentheses
function _bin_list(io, v::AbstractVector)
    println(io)
    println(io, length(v))
    write(io, '(')
    write(io, v)
    write(io, ')')
end

# every `nonuniform List<...>` of an OpenFOAM binary file, in file order
function _read_foam_lists(path, ::Type{T}) where T
    b = read(path)
    tag = Vector{UInt8}("nonuniform List<")
    out = Vector{T}[]
    i = 1
    while (r = findnext(tag, b, i)) !== nothing
        j = findnext(==(UInt8('>')), b, last(r)) + 1
        while isspace(Char(b[j])); j += 1; end
        k = j
        while isdigit(Char(b[k])); k += 1; end
        n = parse(Int, String(b[j:k-1]))
        while b[k] != UInt8('('); k += 1; end
        v = Vector{T}(undef, n)
        copyto!(reinterpret(UInt8, v), 1, b, k + 1, n * sizeof(T))
        push!(out, v)
        i = k + 1 + n * sizeof(T)
    end
    out
end

# NEW SECTION. A mesh as an OpenFOAM case

const FoamPatch = @NamedTuple{name::String, faces::UnitRange{Int}, type::String, index::Int, extra::String}

# the cells 1:n_cells of a host mesh as an OpenFOAM case: internal faces in upper-triangular order (by lower cell, then
# upper), each owned by its lower cell, then the patches; `flip` marks a face written against its mesh orientation
# (nodes reversed, flux negated); `points` the mesh node of each written point; 2D written one cell thick with an
# empty frontAndBack patch past the mesh faces
struct FoamLayout{M}
    host::M
    n_cells::Int
    faces::Vector{Int}
    flip::BitVector
    n_internal::Int
    patches::Vector{FoamPatch}
    points::Vector{Int}
end

# the layout the OpenFOAM writer, the checkpoints and the readers share; `ghosts` (a decomposed mesh) every local cell
function FoamLayout(mesh::AbstractMesh; ghosts=false)
    m = Mesh._host_mesh(mesh)
    nb, nf = length(m.boundary_cellsID), length(m.face_area)
    FoamLayout(m, length(m.cell_volume), nb+1:nf, foam_patches(m), 1:length(m.node_coords))
end

# the mesh's own patches
foam_patches(m) = [(name=String(b.name), faces=Int(first(b.IDs_range)):Int(last(b.IDs_range)), type="patch", index=i,
    extra="") for (i, b) ∈ enumerate(m.boundaries)]

# `internal` the mesh faces between written cells; `patches` with mesh faces, written in this order
function FoamLayout(m, n_cells, internal, patches, points)
    owners(f) = m.face_ownerCells[f]
    internal = sort!(collect(internal); by = f -> minmax(owners(f)...))
    faces, written = copy(internal), FoamPatch[]
    for p ∈ patches
        push!(written, (; p..., faces=length(faces) .+ (1:length(p.faces))))
        append!(faces, p.faces)
    end
    m isa Mesh2 && push!(written, (name="frontAndBack", faces=length(faces) .+ (1:2n_cells), type="empty", index=0, extra=""))
    flip = BitVector([(c = owners(f); c[1] > c[2]) for f ∈ faces])
    FoamLayout(m, n_cells, faces, flip, length(internal), written, collect(Int, points))
end

_int(l::FoamLayout) = _get_int(l.host)

# the cells either side of written face k, owner first
_owner(l, k) = (c = l.host.face_ownerCells[l.faces[k]]; l.flip[k] ? c[2] : c[1])
_neighbour(l, k) = (c = l.host.face_ownerCells[l.faces[k]]; l.flip[k] ? c[1] : c[2])

# node values at the written points
_point_values(l::FoamLayout, v) = v[l.points]
_point_values(l::FoamLayout{<:Mesh2}, v) = (w = v[l.points]; [w; w])

# the written point of each mesh node (0 for a node not written)
_point_labels(l) = (label = zeros(Int, length(l.host.node_coords)); label[l.points] = eachindex(l.points); label)

# owner of each written face (the 2D front and back faces last) and neighbour of each internal face, from 1
_foam_owner(l) = [[_owner(l, k) for k ∈ eachindex(l.faces)]; l.host isa Mesh2 ? repeat(1:l.n_cells; inner=2) : Int[]]
_foam_neighbour(l) = [_neighbour(l, k) for k ∈ 1:l.n_internal]

# a labelList file of the mesh integer type
function write_foam_labels(path, values, l::FoamLayout; location="constant/polyMesh", note=nothing)
    I = _int(l)
    open(io -> (write(io, _foam_header("labelList", location, basename(path); label=8sizeof(I), note)); _bin_list(io, I.(values))),
        path, "w")
end

# constant/polyMesh of `l` under `dir`, binary, labels of the mesh integer type
function write_foam_mesh(dir, l::FoamLayout)
    I = _int(l)
    TF = eltype(eltype(l.host.node_coords))
    pm = mkpath(joinpath(dir, "constant", "polyMesh"))
    points, faces = _foam_geometry(l.host, l)
    note = "nPoints: $(length(points)) nCells: $(l.n_cells) nFaces: $(length(faces)) nInternalFaces: $(l.n_internal)"
    hdr(class, object) = _foam_header(class, "constant/polyMesh", object; label=8sizeof(I), scalar=8sizeof(TF), note)
    open(io -> (write(io, hdr("vectorField", "points")); _bin_list(io, points)), joinpath(pm, "points"), "w")
    offsets = I[0; cumsum(length.(faces))]
    open(io -> (write(io, hdr("faceCompactList", "faces")); _bin_list(io, offsets);
        _bin_list(io, I[i - 1 for f ∈ faces for i ∈ f])), joinpath(pm, "faces"), "w")
    write_foam_labels(joinpath(pm, "owner"), _foam_owner(l) .- 1, l; note)
    write_foam_labels(joinpath(pm, "neighbour"), _foam_neighbour(l) .- 1, l; note)
    open(joinpath(pm, "boundary"), "w") do io
        println(io, _foam_header("polyBoundaryMesh", "constant/polyMesh", "boundary"; binary=false))
        println(io, length(l.patches), "\n(")
        for p ∈ l.patches
            println(io, p.name, "\n{\n    type            ", p.type, ";\n    nFaces          ", length(p.faces),
                ";\n    startFace       ", first(p.faces) - 1, ";", p.extra, "\n}")
        end
        println(io, ")")
    end
    nothing
end

# points and the point labels of each written face, outward from its written owner
function _foam_geometry(m::Mesh3, l)
    label = _point_labels(l)
    faces = [(ids = label[m.face_nodes[m.face_nodes_range[f]]]; l.flip[k] ? reverse(ids) : ids) for (k, f) ∈ enumerate(l.faces)]
    m.node_coords[l.points], faces
end

# a 2D mesh one cell thick: each edge a quad, each cell a back and a front face
function _foam_geometry(m::Mesh2, l)
    xy = m.node_coords[l.points]
    label = _point_labels(l)
    N = length(xy)
    dz = sqrt(minimum(m.cell_volume))
    points = [xy; [p + SVector(0, 0, dz) for p ∈ xy]]
    faces = map(enumerate(l.faces)) do (k, f)
        a, b = label[m.face_nodes[m.face_nodes_range[f]]]
        q = [a, b, b + N, a + N]
        n = cross(xy[b] - xy[a], SVector(0, 0, 1))
        (dot(n, m.face_normal[f]) < 0) == l.flip[k] ? q : reverse(q)
    end
    for c ∈ 1:l.n_cells
        ids = m.cell_nodes[m.cell_nodes_range[c]]
        x = m.cell_centre[c]
        ring = sort(label[ids]; by = i -> atan(xy[i][2] - x[2], xy[i][1] - x[1]))
        push!(faces, reverse(ring), ring .+ N)
    end
    points, faces
end

# NEW SECTION. Field files

_class(n, kind) = string(kind, n == 1 ? "Scalar" : n == 3 ? "Vector" : n == 6 ? "SymmTensor" :
    n == 9 ? "Tensor" : throw(ArgumentError("no OpenFOAM field has $n components")), "Field")
_element(n) = n == 1 ? "scalar" : n == 3 ? "vector" : n == 6 ? "symmTensor" : "tensor"
# one element per value (a list counts elements), components interleaved as OpenFOAM stores vectors and tensors
_interleaved(comps, idx) = (n = length(comps); T = eltype(first(comps));
    collect(reinterpret(SVector{n,T}, vec(permutedims(reduce(hcat, [c[idx] for c ∈ comps]))))))

# values of written faces `ks`: a face field's own (negated where flipped when `oriented`), or a cell field's at the
# owner (OpenFOAM evaluates processor and calculated patches again when it reads)
_face_values(comps, l, ks; cell, oriented) = cell ? _interleaved(comps, [_owner(l, k) for k ∈ ks]) :
    _interleaved([oriented ? [l.flip[k] ? -c[l.faces[k]] : c[l.faces[k]] for k ∈ ks] : c[l.faces[ks]] for c ∈ comps], :)

# the patch entry of a field without conditions
_default_entry(p, cell) = (type=cell ? "zeroGradient" : "calculated", body="")

# component arrays `comps` (host, one element type) of a cell or face field as a binary field file of time `location`;
# `entry(patch, cell)` each patch's type and body (an empty body writes the values); `oriented`: a flux; `on_patch`,
# patch name => component arrays of values given on that patch
function write_foam_field(path, comps, l::FoamLayout; cell=true, location, units=nothing, oriented=false, entry=_default_entry,
        on_patch=Dict{String,Tuple{Vector{Float64}}}())
    T = eltype(first(comps))
    n = length(comps)
    open(path, "w") do io
        write(io, _foam_header(_class(n, cell ? "vol" : "surface"), location, basename(path); label=8sizeof(_int(l)), scalar=8sizeof(T)))
        oriented && !cell && println(io, "oriented        oriented;")
        write(io, _foam_dimensions(units))
        write(io, "internalField   nonuniform List<$(_element(n))>")
        _bin_list(io, cell ? _interleaved(comps, 1:l.n_cells) : _face_values(comps, l, 1:l.n_internal; cell, oriented))
        println(io, ";\nboundaryField\n{")
        for p ∈ l.patches
            e = p.type ∈ ("empty", "processor") ? (type=p.type, body="") : entry(p, cell)
            print(io, "\t", p.name, "\n\t{\n\t\ttype ", e.type, ";\n", e.body)
            if isempty(e.body) && e.type != "empty"
                write(io, "\t\tvalue nonuniform List<$(_element(n))>")
                _bin_list(io, haskey(on_patch, p.name) ? _interleaved(on_patch[p.name], :) : _face_values(comps, l, p.faces; cell, oriented))
                println(io, ";")
            end
            println(io, "\t}")
        end
        println(io, "}")
    end
    nothing
end

# node values: calculated on each patch, as its type on processor and empty patches
function write_foam_point_field(path, comps, l::FoamLayout; location, units=nothing)
    comps = map(c -> _point_values(l, c), comps)
    n = length(comps)
    open(path, "w") do io
        write(io, _foam_header(_class(n, "point"), location, basename(path); label=8sizeof(_int(l)), scalar=8sizeof(eltype(first(comps)))))
        write(io, _foam_dimensions(units))
        write(io, "internalField   nonuniform List<$(_element(n))>")
        _bin_list(io, _interleaved(comps, :))
        println(io, ";\nboundaryField\n{")
        foreach(p -> println(io, "\t", p.name, "\n\t{\n\t\ttype ", p.type == "patch" ? "calculated" : p.type, ";\n\t}"), l.patches)
        println(io, "}")
    end
end

# whether `dir` holds the polyMesh of `l`: its point count and face connectivity (other entries, such as patch types
# or zones, are the user's)
function _foam_mesh_matches(dir, l::FoamLayout)
    all(n -> isfile(joinpath(dir, n)), ("points", "faces", "owner", "neighbour", "boundary")) || return false
    _foam_declared_count(joinpath(dir, "points")) == length(_point_values(l, l.points)) || return false
    owner = FoamMesh.read_owner(joinpath(dir, "owner"), Int, Float64)
    neighbour = FoamMesh.read_neighbour(joinpath(dir, "neighbour"), Int, Float64)
    owner == _foam_owner(l) && filter(>(0), neighbour) == _foam_neighbour(l) # padded entries (-1) are not faces
end

# OpenFOAM utilities refuse a field without the entry; an undeclared field is written dimensionless
_foam_dimensions(::Nothing) = "dimensions      [0 0 0 0 0 0 0];\n"
_foam_dimensions(d) = "dimensions      [$(join(d.exponents, ' '))];\n"

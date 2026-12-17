# NEW SECTION. OpenFOAM binary files

_foam_header(class, location, object; binary=true, label=32, scalar=64) = """
FoamFile
{
    version     2.0;
    format      $(binary ? "binary" : "ascii");$(binary ? "\n    arch        \"LSB;label=$label;scalar=$scalar\";" : "")
    class       $class;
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

# NEW SECTION. Checkpoint files: a mesh in its own face order, fields as their component arrays

"""
    FoamLayout(mesh)

How the cells and faces of `mesh` are written as an OpenFOAM case: internal faces, then each
patch, in the mesh's own order and orientation (so face values need no reordering); a 2D mesh is
written one cell thick, with a `frontAndBack` patch of type `empty`.
"""
struct FoamLayout{M}
    host::M        # the mesh, a host copy
    n_cells::Int
    faces::Vector{Int}  # mesh face of each written face
    n_internal::Int
    patches::Vector{Tuple{String,UnitRange{Int},String}} # name, written faces, type
end

function FoamLayout(mesh::AbstractMesh)
    m = Mesh._host_mesh(mesh)
    nb = length(m.boundary_cellsID)
    nf = length(m.face_area)
    patches = [(String(b.name), (nf - nb) .+ (Int(first(b.IDs_range)):Int(last(b.IDs_range))), "patch")
        for b ∈ m.boundaries]
    nc = length(m.cell_volume)
    m isa Mesh2 && push!(patches, ("frontAndBack", nf .+ (1:2nc), "empty"))
    FoamLayout(m, nc, [nb+1:nf; 1:nb], nf - nb, patches)
end

_class(n, cell) = string(cell ? "vol" : "surface", n == 1 ? "Scalar" : n == 3 ? "Vector" : n == 6 ? "SymmTensor" :
    n == 9 ? "Tensor" : throw(ArgumentError("no OpenFOAM field has $n components")), "Field")
_element(n) = n == 1 ? "scalar" : n == 3 ? "vector" : n == 6 ? "symmTensor" : "tensor"
# interleaved per element, as OpenFOAM stores vectors and tensors
_interleaved(comps, idx) = vec(permutedims(reduce(hcat, [c[idx] for c ∈ comps])))

"""
    write_foam_field(path, comps, layout; cell=true, location)

Writes the component arrays `comps` (host vectors of one element type) of a cell field
(`cell=true`) or a face field as an OpenFOAM binary field file of the time directory `location`; read
back by `read_foam_field`.
"""
function write_foam_field(path, comps, l::FoamLayout; cell=true, location)
    T = eltype(first(comps))
    n = length(comps)
    name = basename(path)
    open(path, "w") do io
        write(io, _foam_header(_class(n, cell), location, name; label=8sizeof(_get_int(l.host)),
            scalar=8sizeof(T)))
        println(io, "dimensions      [0 0 0 0 0 0 0];")
        write(io, "internalField   nonuniform List<$(_element(n))>")
        _bin_list(io, _interleaved(comps, cell ? (1:l.n_cells) : l.faces[1:l.n_internal]))
        println(io, ";")
        println(io, "boundaryField\n{")
        for (patch, r, type) ∈ l.patches
            print(io, "\t", patch, "\n\t{\n\t\ttype ", type == "empty" ? "empty" : cell ? "zeroGradient" : "calculated", ";")
            if type != "empty" && !cell
                write(io, "\n\t\tvalue nonuniform List<$(_element(n))>")
                _bin_list(io, _interleaved(comps, l.faces[r]))
                print(io, ";")
            end
            println(io, "\n\t}")
        end
        println(io, "}")
    end
    nothing
end

"""
    read_foam_field(path, ::Type{T}, n, layout; cell=true)

The `n` component arrays (element type `T`, the type written) of a field written by `write_foam_field`.
"""
function read_foam_field(path, ::Type{T}, n, l::FoamLayout; cell=true) where T
    lists = _read_foam_lists(path, T)
    vals = reduce(vcat, lists; init=T[])
    m = cell ? l.n_cells : length(l.faces)
    length(vals) == n*m || error("$path holds $(length(vals) ÷ n) values, the mesh has $m $(cell ? "cells" : "faces")")
    order = cell ? (1:m) : l.faces
    comps = [Vector{T}(undef, m) for _ ∈ 1:n]
    for (k, i) ∈ enumerate(order), c ∈ 1:n
        comps[c][i] = vals[n*(k - 1) + c]
    end
    comps
end

"""
    write_foam_mesh(dir, layout)

Writes `constant/polyMesh` of `layout` under `dir`, OpenFOAM binary, labels of the mesh integer type.
"""
function write_foam_mesh(dir, l::FoamLayout)
    m = l.host
    I = _get_int(m)
    TF = eltype(eltype(m.node_coords))
    pm = mkpath(joinpath(dir, "constant", "polyMesh"))
    hdr(class, object) = _foam_header(class, "constant/polyMesh", object; label=8sizeof(I), scalar=8sizeof(TF))
    points, faces, owner = _foam_geometry(m, l)
    open(io -> (write(io, hdr("vectorField", "points")); _bin_list(io, points)), joinpath(pm, "points"), "w")
    offsets = I[0; cumsum(length.(faces))]
    open(io -> (write(io, hdr("faceCompactList", "faces")); _bin_list(io, offsets);
        _bin_list(io, I[i - 1 for f ∈ faces for i ∈ f])), joinpath(pm, "faces"), "w")
    open(io -> (write(io, hdr("labelList", "owner")); _bin_list(io, I.(owner .- 1))), joinpath(pm, "owner"), "w")
    neighbour = I[m.face_ownerCells[f][2] - 1 for f ∈ l.faces[1:l.n_internal]]
    open(io -> (write(io, hdr("labelList", "neighbour")); _bin_list(io, neighbour)), joinpath(pm, "neighbour"), "w")
    open(joinpath(pm, "boundary"), "w") do io
        println(io, _foam_header("polyBoundaryMesh", "constant/polyMesh", "boundary"; binary=false))
        println(io, length(l.patches), "\n(")
        for (name, r, type) ∈ l.patches
            println(io, name, "\n{\n    type            ", type, ";\n    nFaces          ", length(r),
                ";\n    startFace       ", first(r) - 1, ";\n}")
        end
        println(io, ")")
    end
    nothing
end

# points, the nodes of each written face (outward from its owner) and its owner
function _foam_geometry(m::Mesh3, l)
    m.node_coords, [m.face_nodes[m.face_nodes_range[f]] for f ∈ l.faces], [m.face_ownerCells[f][1] for f ∈ l.faces]
end

# a 2D mesh one cell thick: each edge a quad, each cell a back and a front face
function _foam_geometry(m::Mesh2, l)
    xy = m.node_coords
    N = length(xy)
    dz = sqrt(minimum(m.cell_volume))
    points = [xy; [p + SVector(0, 0, dz) for p ∈ xy]]
    faces = map(l.faces) do f
        a, b = m.face_nodes[m.face_nodes_range[f]]
        q = [a, b, b + N, a + N]
        n = cross(xy[b] - xy[a], SVector(0, 0, 1))
        dot(n, m.face_normal[f]) < 0 ? reverse(q) : q
    end
    owner = [m.face_ownerCells[f][1] for f ∈ l.faces]
    for c ∈ eachindex(m.cell_volume)
        ids = m.cell_nodes[m.cell_nodes_range[c]]
        x = m.cell_centre[c]
        ring = sort(ids; by = i -> atan(xy[i][2] - x[2], xy[i][1] - x[1]))
        push!(faces, reverse(ring), ring .+ N)
    end
    append!(owner, repeat(1:length(m.cell_volume); inner=2))
    points, faces, owner
end

export surface_mesh, split_patch

# NEW SECTION: the mesh of a surface

"""
    surface_mesh(mesh, patches...)

The 2D mesh of the `patches` of a 3D `mesh`, a cell on each of their faces, for the region of a film that flows over them:

```julia
film = Physics(flow=EFM(...), material=Newtonian(...), domain=surface_mesh(mesh, :floor))
```

Its cells lie where the faces do, on a flat or curved surface, and their normals point into the 3D mesh. Its boundary patches have
the names of the patches of `mesh` that share an edge with the surface: the film leaves through the edges `:outlet` where the
surface meets the patch `:outlet`. A hole in the surface is a patch of its own ([`split_patch`](@ref)). Call it before the
mesh is adapted to a backend.
"""
function surface_mesh(mesh, patches::Symbol...)
    _on_serial_mesh(mesh, "a surface_mesh")
    mesh isa Mesh3 && mesh.face_area isa Array || throw(ArgumentError("surface_mesh takes a 3D mesh, before it is adapted to a backend"))
    isempty(patches) && throw(ArgumentError("surface_mesh: give the patches of the surface, among $(join(repr.(get_boundaries(mesh.boundaries).name), ", "))"))
    on_surface = reduce(vcat, (collect(patch_ids(mesh, p)) for p ∈ patches))
    isempty(on_surface) && throw(ArgumentError("surface_mesh: the patches $(join(patches, ", ")) have no faces"))
    TI, TF = _get_int(mesh), float_type(mesh)
    edges(nodes) = zip(nodes, Iterators.flatten((Iterators.drop(nodes, 1), first(nodes))))
    corners(f) = mesh.face_nodes[mesh.face_nodes_range[f]]

    # the nodes of the surface, those of each cell in the order that turns its normal into the 3D mesh
    polygons = [reverse(corners(f)) for f ∈ on_surface]
    used = sort!(unique(reduce(vcat, polygons)))
    new_id = Dict(n => TI(i) for (i, n) ∈ enumerate(used))
    polygons = [[new_id[n] for n ∈ p] for p ∈ polygons]

    # the cells on each edge, and the patch beyond it
    cells_on = Dict{NTuple{2,TI},Vector{Tuple{TI,NTuple{2,TI}}}}()
    for (c, p) ∈ enumerate(polygons), (a, b) ∈ edges(p)
        push!(get!(() -> Tuple{TI,NTuple{2,TI}}[], cells_on, minmax(a, b)), (c, (a, b)))
    end
    all(<=(2) ∘ length, values(cells_on)) || throw(ArgumentError("surface_mesh: more than two faces of the surface meet at an edge"))
    beyond = Dict{NTuple{2,TI},Symbol}()
    for b ∈ mesh.boundaries, f ∈ (b.name ∈ patches ? () : b.IDs_range), (p, q) ∈ edges(corners(f))
        haskey(new_id, p) && haskey(new_id, q) && (beyond[minmax(new_id[p], new_id[q])] = b.name)
    end

    # the faces: the edges with one cell, by patch, then those between two cells
    interior = sort!([k for (k, on) ∈ cells_on if length(on) == 2])
    outer = [k for (k, on) ∈ cells_on if length(on) == 1]
    all(k -> haskey(beyond, k), outer) || throw(ArgumentError("surface_mesh: an edge of the surface touches no other patch"))
    names = [b.name for b ∈ mesh.boundaries if b.name ∈ values(beyond) && any(k -> beyond[k] === b.name, outer)]
    order, boundaries = NTuple{2,TI}[], Boundary{Symbol,UnitRange{TI}}[]
    for name ∈ names
        start = length(order) + 1
        append!(order, sort!(filter(k -> beyond[k] === name, outer)))
        push!(boundaries, Boundary(name, UnitRange{TI}(start, length(order))))
    end
    nb = length(order)
    append!(order, interior)

    o, z = zero(SVector{3,TF}), zero(TF)
    faces, face_nodes = Face2D{TF,SVector{2,TI},SVector{3,TF},UnitRange{TI}}[], TI[]
    around = [Tuple{TI,TI,Int8}[] for _ ∈ polygons] # (face, neighbour, sign) of each cell
    for (f, k) ∈ enumerate(order)
        on = cells_on[k]
        (owner, ends), other = first(on), first(last(on))
        push!(faces, Face2D(UnitRange{TI}(2f - 1, 2f), SVector{2,TI}(owner, other), o, o, o, z, z, z))
        append!(face_nodes, ends) # the owner on the left of them
        f > nb && (push!(around[owner], (f, other, 1)); push!(around[other], (f, owner, -1)))
    end
    ranges(lists) = (last_ = cumsum(length.(lists)); [UnitRange{TI}(l - length(x) + 1, l) for (x, l) ∈ zip(lists, last_)])
    cells = [Cell(o, z, n, f) for (n, f) ∈ zip(ranges(polygons), ranges(around))]
    column(i) = [x[i] for a ∈ around for x ∈ a]
    cell_nodes = reduce(vcat, polygons)
    node_cells, node_ranges = cells_of_nodes(cell_nodes, ranges(polygons), length(used))
    boundary_cells = TI[f.ownerCells[1] for f ∈ faces[1:nb]]
    compute_geometry!(Mesh2(cells, cell_nodes, column(1), column(2), column(3), faces, face_nodes, face_gDiff_coefficients(faces), boundaries,
        Node.(mesh.node_coords[used], node_ranges), node_cells, boundary_cells, boundary_cell_faces(boundary_cells)...,
        zeros(TI, length(cells)), Symbol[], Pair{Symbol,Vector{TI}}[], no_connections(cell_nodes, TF), mesh.values, fill(o, length(cells))))
end

"""
    SurfaceFaces(mesh, side)

The cells of a surface mesh as the faces of a patch, for an interface with another region: of the `:surface` of a film, their
normals into the mesh it was made from, or of its `:underside` on the wall.
"""
struct SurfaceFaces{F,C,R,T} <: AbstractMesh
    faces::F
    boundary_cellsID::C
    boundary_cells::C
    boundary_cell_faces_range::R
    boundary_cell_faces::C
    values::Val{T}
end
function SurfaceFaces((; cell_centre, cell_normal, cell_volume, cell_nodes, values)::SurfaceMesh, side::Symbol)
    cells = similar(cell_nodes, length(cell_volume))
    cells .= 1:length(cells)
    SurfaceFaces((; centre=cell_centre, normal=side === :surface ? cell_normal : -cell_normal, area=cell_volume, delta=cell_volume), cells, cells,
        map(i -> i:i, cells), cells, values)
end
Adapt.@adapt_structure SurfaceFaces
value_type(::SurfaceFaces{<:Any,<:Any,<:Any,T}) where T = T
_mesh_dim(::SurfaceFaces) = 3
_get_int(s::SurfaceFaces) = eltype(s.boundary_cellsID)
is_side(mesh, side) = false
on_surface(faces) = false # whether they are those of a SurfaceFaces
on_surface(::SurfaceFaces) = true
is_side(::SurfaceMesh, side) = side ∈ (:surface, :underside)

# `part`, some `cells` of `mesh` or all in another precision, with their normals where `mesh` is that of a surface
_embedded(part, mesh, cells) = part
_embedded(part, (; cell_normal)::SurfaceMesh, cells) =
    _rewrapped(part, part.connections, part.values, (SVector{3,float_type(part)}.(cell_normal[cells]),))
_in_plane(mesh, what) = mesh isa SurfaceMesh && throw(ArgumentError("$what does not take a surface_mesh: make it again from its 3D mesh"))

# NEW SECTION: a patch cut in two

"""
    split_patch(mesh, patch, name, shape)

`mesh` with the faces of `patch` whose centre lies in `shape` (an `AbstractShape` or a function `x -> Bool`) as a patch `name` of their
own: the hole of a drain in a floor, `split_patch(mesh, :floor, :drain, Cylinder(...))`. Call it before the mesh is adapted to a
backend or distributed.
"""
function split_patch(mesh, patch::Symbol, name::Symbol, shape)
    _on_serial_mesh(mesh, "split_patch")
    mesh.face_area isa Array && isempty(mesh.connections) || throw(ArgumentError(
        "split_patch: call it before adapting the mesh to a backend and before connecting its periodic patches"))
    isnothing(boundary_index(mesh.boundaries, name)) || throw(ArgumentError("split_patch: the mesh has a patch :$name already"))
    ids, TI = patch_ids(mesh, patch), _get_int(mesh)
    cut = [inside(shape, mesh.face_centre[f]) for f ∈ ids]
    any(cut) && !all(cut) || throw(ArgumentError("split_patch: the shape holds $(any(cut) ? "every face" : "no face") of :$patch"))
    order = collect(1:length(mesh.face_area))
    order[ids] = [ids[.!cut]; ids[cut]]
    n = count(!, cut)
    boundaries = reduce(vcat, (b.name === patch ? [Boundary(patch, UnitRange{TI}(ids[1:n])), Boundary(name, UnitRange{TI}(ids[n+1:end]))] : [b]
        for b ∈ mesh.boundaries))
    cut_mesh = typeof(mesh).name.wrapper(mesh.cells, mesh.cell_nodes, mesh.cell_faces, mesh.cell_neighbours, mesh.cell_nsign, mesh.faces[order], mesh.face_nodes,
        boundaries, mesh.nodes, mesh.node_cells, mesh.boundary_cellsID[order[1:length(mesh.boundary_cellsID)]], mesh.cell_group, mesh.groups, mesh.face_groups)
    _embedded(with_value_type(cut_mesh, value_type(mesh)), mesh, :)
end

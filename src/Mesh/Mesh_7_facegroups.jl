export add_facegroup!, facegroups, facegroup, add_baffle

# NEW SECTION: face groups

"""
    add_facegroup!(mesh, name, shape)
    add_facegroup!(mesh, name, faces)

Names the interior faces of `mesh` whose centre lies in `shape` (an `AbstractShape`, such as a thin `Box`, or a function
`x -> Bool`), or those of the index list `faces`, as the face group `name`. The name changes neither the mesh nor the
results: [`add_baffle`](@ref) makes a wall of the group. A face belongs to one group at most. Returns the mesh.
"""
function add_facegroup!(mesh, name::Symbol, shape)
    centres = Array(mesh.face_centre)
    faces = [f for f ∈ length(mesh.boundary_cellsID)+1:length(centres) if inside(shape, centres[f])]
    isempty(faces) && throw(ArgumentError("face group :$name: no interior face has its centre in $(nameof(typeof(shape)))"))
    add_facegroup!(mesh, name, faces)
end
function add_facegroup!(mesh, name::Symbol, faces::AbstractVector{<:Integer})
    _on_serial_mesh(mesh, "face group :$name")
    interior = length(mesh.boundary_cellsID)+1:length(mesh.face_area)
    all(∈(interior), faces) || throw(ArgumentError("face group :$name: it takes interior faces, $interior of this mesh"))
    has_facegroup(mesh, name) && throw(ArgumentError("face group :$name exists already"))
    for (other, taken) ∈ mesh.face_groups
        n = count(∈(Set(taken)), faces)
        n == 0 || throw(ArgumentError("face group :$name: $n of its faces belong to :$other already; a face belongs to one group at most"))
    end
    push!(mesh.face_groups, name => sort!(unique(_get_int(mesh).(faces))))
    mesh
end

"""
    facegroups(mesh)

The face groups of `mesh`: `name => (; faces, area)` with the face count and the total area of each (on a distributed
mesh a face between two ranks counts on one of them).
"""
function facegroups(mesh)
    n, A, owners = n_owned_cells(mesh), Array(mesh.face_area), Array(mesh.face_ownerCells)
    first_cell(f) = argmin(c -> global_cell_index(mesh, c), owners[f])
    map(mesh.face_groups) do (name, faces)
        own = filter(f -> first_cell(f) <= n, faces)
        name => (faces=length(own), area=sum(A[own]; init=zero(eltype(A))))
    end
end

"""
    facegroup(mesh, name)

The faces of the face group `name` (indices into the mesh's faces, on the host).
"""
function facegroup(mesh, name::Symbol)
    k = findfirst(g -> first(g) == name, mesh.face_groups)
    isnothing(k) && throw(ArgumentError("no face group :$name; the mesh has " * (isempty(mesh.face_groups) ?
        "none (add one with add_facegroup!(mesh, :$name, shape))" : join(":" .* string.(first.(mesh.face_groups)), ", "))))
    copy(last(mesh.face_groups[k]))
end

has_facegroup(mesh, name) = any(g -> first(g) == name, mesh.face_groups)

# the groups with their faces renumbered by `new_id`, without the faces whose new number is 0
_renumbered(face_groups, new_id) =
    [name => sort!(filter!(!iszero, new_id[faces])) for (name, faces) ∈ face_groups]

# a patch and a face group of one name would let the flow through part of what looks like a wall
function check_face_groups(mesh)
    for (name, _) ∈ mesh.face_groups
        isnothing(boundary_index(mesh.boundaries, name)) || throw(ArgumentError("group :$name has outer faces (a patch) and " *
            "interior faces, which the flow would cross: `mesh = add_baffle(mesh, :$name)` makes them part of the patch, or " *
            "take them out of the group in the mesher"))
    end
end

# NEW SECTION: the named faces of a mesh file

# the cells holding all of `nodes`: one beside an outer face, two beside an interior one
cells_beside(nodes, cells_of) = filter(c -> all(n -> c ∈ cells_of(n), nodes), cells_of(first(nodes)))

# the groups `name => faces` of a mesh file by the cells beside each face: (patches, interior), the outer and the interior
# faces of each name. `nodes_of(face)` and `cells_of(node)` read the file's connectivity
function classify_faces(named, nodes_of, cells_of)
    owner = Dict{Vector{Int},Symbol}()
    patches, interior = empty(named), empty(named)
    for (name, faces) ∈ named
        sides = map(faces) do f
            key = sort!(Int.(nodes_of(f)))
            haskey(owner, key) && throw(ArgumentError("a face of group :$name is in group :$(owner[key]) already: a face " *
                "belongs to one group at most, once"))
            owner[key] = name
            length(cells_beside(nodes_of(f), cells_of))
        end
        all(∈(1:2), sides) || throw(ArgumentError("group :$name has $(count(∉(1:2), sides)) faces that are not faces of the cells"))
        outer = faces[sides .== 1]
        length(outer) < length(faces) && push!(interior, name => faces[sides .== 2])
        (isempty(faces) || !isempty(outer)) && push!(patches, name => outer)
    end
    patches, interior
end

# an outer face in no patch would leave its cell open; `open` holds the nodes of each such face
check_outer_faces(open, coords_of) = isempty(open) || throw(ArgumentError("$(length(open)) outer faces of the mesh are in no " *
    "group, the first at $(sum(coords_of, first(open))/length(first(open))): put each outer face in a group of the mesher, its patch"))

# the groups `name => nodes of each face` of a mesh file as name => faces of the mesh
function faces_at(mesh, named)
    cells_of(n) = view(mesh.node_cells, mesh.node_cells_range[n])
    face_at(nodes) = only(f for f ∈ view(mesh.cell_faces, mesh.cell_faces_range[first(cells_beside(nodes, cells_of))])
        if issetequal(view(mesh.face_nodes, mesh.face_nodes_range[f]), nodes))
    [name => face_at.(faces) for (name, faces) ∈ named]
end

# the interior faces of each name as a face group of the mesh; its outer faces are in a patch already
function name_interior_faces!(mesh, named; message=true)
    for (name, all_faces) ∈ named
        faces = filter(>(length(mesh.boundary_cellsID)), all_faces)
        isempty(faces) && continue
        add_facegroup!(mesh, name, faces)
        message && @info "Face group :$name: $(length(faces)) interior faces, which the flow crosses. `add_baffle(mesh, :$name)` makes them a wall."
    end
    mesh
end

# NEW SECTION: baffles

"""
    add_baffle(mesh, name) -> mesh

A new mesh in which each interior face of the face group `name` ([`add_facegroup!`](@ref), or a named group of a mesh file)
is two boundary faces, one per side, in the patch `name`: a wall of zero thickness inside the mesh, whose condition holds
on both sides. A group that also has outer faces joins their patch. The two sides share no node, except on a free edge
of the baffle, so node values do not mix across it. Call it before the mesh is adapted to a backend or distributed.

```julia
mesh = add_baffle(UNV3D_mesh("tank.unv"), :plate) # then a condition on :plate for each field
```
"""
function add_baffle(mesh, name::Symbol)
    _on_serial_mesh(mesh, "baffle :$name")
    mesh.face_area isa Array || throw(ArgumentError("baffle :$name: call add_baffle before adapting the mesh to a backend"))
    isempty(mesh.connections) || throw(ArgumentError("baffle :$name: call add_baffle before connecting periodic patches"))
    TI, plate = _get_int(mesh), facegroup(mesh, name)
    nbfaces = length(mesh.boundary_cellsID)

    # the new faces as (old face, side); side 2 is a face of the plate seen from its second cell
    old = [b.name => b.IDs_range for b ∈ mesh.boundaries]
    name ∈ first.(old) || push!(old, name => TI(1):TI(0))
    order, boundaries = Tuple{TI,Int}[], eltype(mesh.boundaries)[]
    for (patch, faces) ∈ old
        start = length(order) + 1
        append!(order, ((f, 1) for f ∈ faces))
        patch == name && append!(order, ((f, side) for side ∈ 1:2 for f ∈ plate))
        push!(boundaries, Boundary(patch, UnitRange{TI}(start, length(order))))
    end
    nb = length(order)
    on_plate = Set(plate)
    append!(order, ((TI(f), 1) for f ∈ nbfaces+1:length(mesh.face_area) if f ∉ on_plate))
    new_id = zeros(TI, length(mesh.face_area))
    foreach(((i, (f, _)),) -> f ∈ on_plate || (new_id[f] = i), enumerate(order))

    faces, face_nodes = eltype(mesh.faces)[], TI[]
    for (f, side) ∈ order
        face, start = mesh.faces[f], length(face_nodes) + 1
        nodes = mesh.face_nodes[face.nodes_range]
        append!(face_nodes, side == 1 ? nodes : reverse(nodes))
        if f ∈ on_plate
            c = face.ownerCells[side]
            face = @set face.ownerCells = typeof(face.ownerCells)(c, c)
            side == 2 && (face = @set face.normal = -face.normal)
            face = _boundary_face(mesh, face, nodes)
        end
        push!(faces, @set face.nodes_range = UnitRange{TI}(start, length(face_nodes)))
    end

    kept = [j for j ∈ eachindex(mesh.cell_faces) if !iszero(new_id[mesh.cell_faces[j]])]
    before = cumsum([0; [!iszero(new_id[f]) for f ∈ mesh.cell_faces]]) # entries kept before each
    cells = [(@set cell.faces_range = UnitRange{TI}(before[first(cell.faces_range)] + 1, before[last(cell.faces_range) + 1]))
        for cell ∈ mesh.cells]

    coords, cell_nodes = copy(mesh.node_coords), copy(mesh.cell_nodes)
    separate_nodes!(coords, cells, cell_nodes, faces, face_nodes, nb, (new for (new, (f, _)) ∈ enumerate(view(order, 1:nb)) if f ∈ on_plate))
    node_cells, ranges = cells_of_nodes(cell_nodes, mesh.cell_nodes_range, length(coords))
    typeof(mesh).name.wrapper(cells, cell_nodes, new_id[mesh.cell_faces[kept]], mesh.cell_neighbours[kept], mesh.cell_nsign[kept],
        faces, face_nodes, boundaries, Node.(coords, ranges), node_cells, TI[f.ownerCells[1] for f ∈ view(faces, 1:nb)],
        copy(mesh.cell_group), copy(mesh.groups), _renumbered(filter(g -> first(g) != name, mesh.face_groups), new_id))
end

# the cells around a node of the faces `at` that no chain of interior faces through the node joins (the two sides of a
# baffle) get a node each: new ones are added to `coords`
function separate_nodes!(coords, cells, cell_nodes, faces, face_nodes, nb, at)
    touched = falses(length(coords))
    foreach(f -> touched[view(face_nodes, faces[f].nodes_range)] .= true, at)
    corners, corner = NTuple{2,Int}[], Dict{NTuple{2,Int},Int}() # (cell, position in cell_nodes); (cell, node) => corner
    for (c, cell) ∈ enumerate(cells), j ∈ cell.nodes_range
        touched[cell_nodes[j]] || continue
        push!(corners, (c, j))
        corner[(c, cell_nodes[j])] = length(corners)
    end
    links = NTuple{2,Int}[]
    for f ∈ nb+1:length(faces), j ∈ faces[f].nodes_range
        n = face_nodes[j]
        touched[n] && push!(links, Tuple(corner[(c, n)] for c ∈ faces[f].ownerCells))
    end
    root, node_of, kept = joined(length(corners), links), Dict{Int,Int}(), Set{Int}()
    for (k, (_, j)) ∈ enumerate(corners)
        n = cell_nodes[j]
        get!(node_of, root[k]) do
            n ∈ kept && (push!(coords, coords[n]); return length(coords))
            push!(kept, n)
            n
        end
    end
    for f ∈ eachindex(faces), j ∈ faces[f].nodes_range
        touched[face_nodes[j]] && (face_nodes[j] = node_of[root[corner[(faces[f].ownerCells[1], face_nodes[j])]]])
    end
    foreach(((k, (_, j)),) -> cell_nodes[j] = node_of[root[k]], enumerate(corners))
    nothing
end

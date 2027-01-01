export orient_faces!, compute_geometry!, radial_direction, circumferential_direction, tangential, edge_normal, cell_normals!, extent_along

# NEW SECTION. Face orientation

"""
    orient_faces!(mesh::Union{Mesh2,Mesh3}) -> mesh

Orders the nodes of every face so that its normal by the right-hand rule (`(p2 - p1) × ẑ` for
the edges of a 2D mesh) points out of its owner cell. Mesh readers call it before
[`compute_geometry!`](@ref), except for formats that define the orientation (OpenFOAM). The
topology of each cell decides; where a cell does not close up, the estimated cell centres do,
with a warning.
"""
function orient_faces!(mesh::Union{Mesh2,Mesh3})
    (; faces, face_nodes, boundary_cellsID) = mesh
    n_bfaces = length(boundary_cellsID)
    normals, centres = _provisional_faces(mesh)
    estimates = _centre_estimates(mesh, centres)
    owner_sign = zeros(Int8, length(faces))
    neighbour_sign = zeros(Int8, length(faces))
    offsets, cell_faces = _all_cell_faces(mesh)
    for c ∈ eachindex(estimates)
        fIDs = @view cell_faces[(offsets[c] + 1):offsets[c + 1]]
        signs, ok = _outward_signs(mesh, fIDs, normals, centres)
        ok || continue
        for (i, f) ∈ enumerate(fIDs)
            faces[f].ownerCells[1] == c ? (owner_sign[f] = signs[i]) : (neighbour_sign[f] = signs[i])
        end
    end
    n_fallback = 0
    for (fID, face) ∈ enumerate(faces)
        flip = if owner_sign[fID] != 0
            owner_sign[fID] < 0
        elseif neighbour_sign[fID] != 0
            neighbour_sign[fID] > 0
        else
            n_fallback += 1
            owner = face.ownerCells[1]
            direction = fID <= n_bfaces ? centres[fID] - estimates[owner] :
                estimates[face.ownerCells[2]] - estimates[owner]
            direction ⋅ normals[fID] < 0
        end
        flip && reverse!(@view face_nodes[face.nodes_range])
    end
    n_fallback > 0 && @warn "orient_faces!: $n_fallback face(s) belong only to cells whose faces do not close up; they were oriented against estimated cell centres, which can fail on skewed cells."
    mesh
end

# each cell's faces, owner and neighbour roles: offsets[c]+1:offsets[c+1] index cell_faces
function _all_cell_faces(mesh)
    (; faces, boundary_cellsID) = mesh
    n_bfaces = length(boundary_cellsID)
    counts = zeros(Int, length(mesh.cells) + 1)
    for (fID, face) ∈ enumerate(faces)
        counts[face.ownerCells[1] + 1] += 1
        fID > n_bfaces && (counts[face.ownerCells[2] + 1] += 1)
    end
    offsets = cumsum(counts)
    cell_faces = Vector{Int}(undef, offsets[end])
    cursor = offsets[1:end-1]
    for (fID, face) ∈ enumerate(faces)
        c = face.ownerCells[1]; cursor[c] += 1; cell_faces[cursor[c]] = fID
        if fID > n_bfaces
            c = face.ownerCells[2]; cursor[c] += 1; cell_faces[cursor[c]] = fID
        end
    end
    offsets, cell_faces
end

# area-weighted normals and centres of the faces in their stored node order
function _provisional_faces(mesh::Mesh3)
    TF = float_type(mesh)
    geometry = [_face_geometry(mesh.nodes, @view(mesh.face_nodes[f.nodes_range]), TF) for f ∈ mesh.faces]
    [a*n for (n, a, _) ∈ geometry], [c for (_, _, c) ∈ geometry]
end

function _provisional_faces(mesh::Mesh2)
    (; nodes, face_nodes) = mesh
    TF = float_type(mesh)
    ends = [(nodes[face_nodes[f.nodes_range[1]]].coords, nodes[face_nodes[f.nodes_range[2]]].coords)
        for f ∈ mesh.faces]
    [edge_normal(a, b) for (a, b) ∈ ends], [(a + b)/2 for (a, b) ∈ ends]
end

function _centre_estimates(mesh::Mesh3, centres)
    offsets, cell_faces = _all_cell_faces(mesh)
    [sum(centres[f] for f ∈ @view cell_faces[(offsets[c] + 1):offsets[c + 1]])/(offsets[c + 1] - offsets[c])
        for c ∈ eachindex(mesh.cells)]
end

_centre_estimates(mesh::Mesh2, centres) = _vertex_averages(mesh)

_vertex_averages(mesh) = [sum(mesh.nodes[n].coords for n ∈ @view mesh.cell_nodes[c.nodes_range])/length(c.nodes_range)
    for c ∈ mesh.cells]

_outward_signs(mesh::Mesh3, fIDs, normals, centres) = _outward_face_signs(
    [@view(mesh.face_nodes[mesh.faces[f].nodes_range]) for f ∈ fIDs], normals[fIDs], centres[fIDs])

_outward_signs(mesh::Mesh2, fIDs, normals, centres) = _outward_edge_signs(mesh.node_coords,
    [(mesh.face_nodes[mesh.faces[f].nodes_range[1]], mesh.face_nodes[mesh.faces[f].nodes_range[2]]) for f ∈ fIDs])

# NEW SECTION. Geometry

"""
    compute_geometry!(mesh::Union{Mesh2,Mesh3}) -> mesh

Computes the geometry of `mesh` in place from its node coordinates and its oriented faces (see
[`orient_faces!`](@ref)): face centres, normals and areas, cell centroids and volumes, the
distances, directions and interpolation weights between them, and the Laplacian face
coefficients. Every mesh reader uses it, and so does `update_geometry!`. 2D meshes lie in the
x-y plane, but those of [`surface_mesh`](@ref).
"""
function compute_geometry!(mesh::Union{Mesh2,Mesh3})
    (; cells, faces, nodes, face_nodes, boundary_cellsID) = mesh
    n_bfaces = length(boundary_cellsID)
    mesh isa SurfaceMesh && cell_normals!(mesh.cell_normal, mesh)
    _face_geometry!(mesh)
    centres, volumes = _cell_centroids(mesh)
    for (cID, cell) ∈ enumerate(cells)
        cells[cID] = Cell(centres[cID], volumes[cID], cell.nodes_range, cell.faces_range)
    end
    for (fID, face) ∈ enumerate(faces)
        if fID <= n_bfaces
            faces[fID] = _boundary_face(mesh, face, @view(face_nodes[face.nodes_range]))
            continue
        end
        C1, C2 = centres[face.ownerCells[1]], centres[face.ownerCells[2]]
        weight, delta, e = weight_delta_e(face.centre - C1, face.centre - C2, C2 - C1, face.normal)
        faces[fID] = _face(face, face.centre, face.normal, e, face.area, delta, weight)
    end
    update_shifts!(mesh)
    update_face_gDiff!(mesh)
end

_face(f::Face3D, centre, normal, e, area, delta, weight) =
    Face3D(f.nodes_range, f.ownerCells, centre, normal, e, area, delta, weight)
_face(f::Face2D, centre, normal, e, area, delta, weight) =
    Face2D(f.nodes_range, f.ownerCells, centre, normal, e, area, delta, weight)

# a boundary face with its weight, delta and e, from the centre of its cell
function _boundary_face(mesh, face, nIDs)
    C = mesh.cell_centre[face.ownerCells[1]]
    weight, delta, e = weight_delta_e(face.centre - C, face.normal, _boundary_distance(mesh, nIDs, face.centre, C))
    _face(face, face.centre, face.normal, e, face.area, delta, weight)
end

_boundary_distance(mesh::Mesh3, nIDs, centre, p) = boundary_distance(mesh.nodes, nIDs, centre, p)
_boundary_distance(mesh::Mesh2, nIDs, centre, p) =
    boundary_distance(mesh.nodes[nIDs[1]].coords, mesh.nodes[nIDs[2]].coords, p)

function _face_geometry(nodes, nIDs, ::Type{TF}) where TF
    apex = sum(nodes[nID].coords for nID ∈ nIDs)/TF(length(nIDs))
    face_geometry(nodes, nIDs, apex)
end

function _face_geometry!(mesh::Mesh3)
    (; faces, nodes, face_nodes) = mesh
    TF = float_type(mesh)
    for (fID, face) ∈ enumerate(faces)
        normal, area, centre = _face_geometry(nodes, @view(face_nodes[face.nodes_range]), TF)
        faces[fID] = _face(face, centre, normal, face.e, area, face.delta, face.weight)
    end
end

function _face_geometry!(mesh::Mesh2)
    (; faces, nodes, face_nodes) = mesh
    TF = float_type(mesh)
    for (fID, face) ∈ enumerate(faces)
        a, b = nodes[face_nodes[face.nodes_range[1]]].coords, nodes[face_nodes[face.nodes_range[2]]].coords
        area = norm(b - a)
        normal = normalize(edge_normal(a, b, up(mesh, face)))
        faces[fID] = _face(face, (a + b)/2, normal, face.e, area, face.delta, face.weight)
    end
end

# 3D: pyramids on the faces about the mean of the face centres; a degenerate cell (zero or
# negative volume) gets a small positive estimate, with a warning
function _cell_centroids(mesh::Mesh3)
    (; faces, boundary_cellsID) = mesh
    TF = float_type(mesh)
    n_bfaces = length(boundary_cellsID)
    estimates = _centre_estimates(mesh, faces.centre)
    sums = fill(zero(SVector{3,TF}), length(estimates))
    triple = zeros(TF, length(estimates))
    max_areas = zeros(TF, length(estimates))
    for (fID, face) ∈ enumerate(faces), (c, s) ∈ _roles(face, fID, n_bfaces)
        v = s*((face.area*face.normal) ⋅ (face.centre - estimates[c]))
        sums[c] += v*(TF(3/4)*face.centre + TF(1/4)*estimates[c])
        triple[c] += v
        max_areas[c] = max(max_areas[c], face.area)
    end
    fixed = 0
    volumes = similar(triple)
    centres = similar(estimates)
    for c ∈ eachindex(estimates)
        centres[c] = abs(triple[c]) > floatmin(TF) ? sums[c]/triple[c] : estimates[c]
        volume = triple[c]/3
        if !(isfinite(volume) && volume > 0)
            volume = max(isfinite(volume) ? abs(volume) : zero(TF), max_areas[c]^TF(1.5)*TF(1e-3))
            fixed += 1
        end
        volumes[c] = volume
    end
    fixed > 0 && @warn "compute_geometry!: $fixed cell(s) had non-positive volume (degenerate/sliver cells); replaced with positive estimates."
    centres, volumes
end

# 2D: area centroid of the triangles fanning each cell about its vertex average, those outside a concave cell negative;
# the cell volume is its area
function _cell_centroids(mesh::Mesh2)
    (; faces, nodes, face_nodes, boundary_cellsID) = mesh
    TF = float_type(mesh)
    n_bfaces = length(boundary_cellsID)
    estimates = _vertex_averages(mesh)
    areas = zeros(TF, length(estimates))
    moments = fill(zero(SVector{3,TF}), length(estimates))
    for (fID, face) ∈ enumerate(faces), (c, s) ∈ _roles(face, fID, n_bfaces)
        a, b = nodes[face_nodes[face.nodes_range[1]]].coords, nodes[face_nodes[face.nodes_range[2]]].coords
        c0 = estimates[c]
        area = s*(((a - c0) × (b - c0)) ⋅ up(mesh, c))/2 # the owner is on the left of a -> b
        areas[c] += area
        moments[c] += area*(c0 + a + b)/3
    end
    centres = [areas[c] > 0 ? moments[c]/areas[c] : estimates[c] for c ∈ eachindex(estimates)]
    mesh isa SurfaceMesh && return centres, areas
    volumes = zeros(TF, length(estimates)) # divergence theorem, exact for any simple polygon
    for (fID, face) ∈ enumerate(faces), (c, s) ∈ _roles(face, fID, n_bfaces)
        volumes[c] += s*((face.centre - centres[c]) ⋅ face.normal)*face.area/2
    end
    centres, volumes
end

# the cells a face bounds, with the sign of its normal out of each
_roles(face, fID, n_bfaces) = fID <= n_bfaces ? ((face.ownerCells[1], 1),) :
    ((face.ownerCells[1], 1), (face.ownerCells[2], -1))

# the normal (b - a) × n of the edge from `a` to `b` of a mesh in the plane of normal n, of the edge's length
@inline edge_normal(a, b, n=SVector{3,eltype(a)}(0, 0, 1)) = (b - a) × n
# the normal of the surface of a 2D mesh in cell `c`, and at a face, the mean of its cells'
up(mesh::Mesh2, c::Integer) = SVector{3,float_type(mesh)}(0, 0, 1)
up((; cell_normal)::SurfaceMesh, c::Integer) = cell_normal[c]
up(mesh::Mesh2, face) = normalize(sum(c -> up(mesh, c), face.ownerCells))
# the part of `v` tangential to the plane of unit normal `n`
@inline tangential(v, n) = v - (v ⋅ n)*n
# the unit radial direction of the offset `r` from the unit axis `a`; zero on the axis
@inline radial_direction(r, a) = (ρ = tangential(r, a); iszero(ρ) ? ρ : normalize(ρ))
# the unit direction of a rotation about the unit axis `a`
@inline circumferential_direction(r, a) = a × radial_direction(r, a)

"""
    cell_normals!(n, mesh)

The unit normal of each cell of a surface mesh into the vector field `n`, by Newell's method over the cell's nodes in
order; `(0, 0, 1)` for a cell of fewer than three nodes or of zero area.
"""
function cell_normals!(n, mesh)
    (; cells, cell_nodes, nodes) = mesh
    foreach_cell(n) do i
        n[i] = _newell_normal(cells[i].nodes_range, cell_nodes, nodes)
    end
end

function _newell_normal(r, cell_nodes, nodes)
    n = zero(fieldtype(eltype(nodes), :coords))
    if length(r) >= 3
        prev = cell_nodes[last(r)]
        for k ∈ r
            curr = cell_nodes[k]
            p, q = nodes[prev].coords, nodes[curr].coords
            n += SVector((p[2] - q[2])*(p[3] + q[3]), (p[3] - q[3])*(p[1] + q[1]), (p[1] - q[1])*(p[2] + q[2]))
            prev = curr
        end
    end
    m = sqrt(n ⋅ n)
    m <= eps(one(m)) && return SVector(zero(m), zero(m), one(m))
    n/m
end

# NEW SECTION. Extent

# max(x⋅n) - min(x⋅n) over the nodes, n a unit vector: the distance between the two Empty planes of a one-cell-thick
# mesh, wherever it sits relative to the origin
function extent_along(mesh, n::SVector{3,F}) where F
    (; node_coords) = mesh
    lo = mapreduce(x -> x ⋅ n, min, node_coords; init=typemax(F))
    hi = mapreduce(x -> x ⋅ n, max, node_coords; init=typemin(F))
    hi - lo
end

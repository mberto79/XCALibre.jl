export get_boundaries
export value_type, float_type, with_value_type, carries_derivatives, n_owned_cells, global_cell_index, _get_int, _get_backend, _mesh_dim, n_components
export bounding_box
export boundary_info, boundary_map
export total_boundary_faces, boundary_index
export norm_static
export wall_normal_distance
export is_boundary
export convert_mesh_float
export faces_around
# export x, y, z # access cell centres
# export xf, yf, zf # access face centres

_get_int(mesh) = eltype(mesh.cell_nodes)
value_type(mesh::AbstractMesh) = _type(mesh.values)
_type(::Val{T}) where T = T
# number type of the geometry, the clock and the reports: that of the fields unless they carry derivatives
float_type(mesh::AbstractMesh) = eltype(mesh.cell_volume)
carries_derivatives(mesh) = value_type(mesh) !== float_type(mesh)
refuse_derivatives(mesh, what) = carries_derivatives(mesh) &&
    throw(ArgumentError("$what cannot carry derivatives (`value_type`): its fields are solved together, in plain numbers only"))

"""
    with_value_type(mesh, T)

`mesh` with fields, coefficients and boundary values of number type `T` (a dual number, for derivatives); its geometry
keeps its float type and every array is shared.
"""
with_value_type(mesh::AbstractMesh, ::Type{T}) where T<:Real = value_type(mesh) === T ? mesh : _with_values(mesh, T)
# cells this rank updates and reduces over (owned cells first, then ghosts on a distributed mesh)
n_owned_cells(mesh) = length(mesh.cells)
# mesh-wide id of local cell i (its index in the undecomposed mesh): serial identity
global_cell_index(mesh, i) = i
# the cell of each boundary face of `faces`
owner_cells(mesh, faces) = view(mesh.boundary_cellsID, faces)
_get_backend(mesh) = _active_backend(get_backend(mesh.boundary_cellsID))
_mesh_dim(::Mesh2) = 2
_mesh_dim(::Mesh3) = 3
# a mesh of a surface in space (`surface_mesh`), whose vectors have three components
const SurfaceMesh = Mesh2{<:Any,<:Any,<:Any,<:Any,<:Any,<:Any,<:Any,<:Any,<:Any,<:Any,<:Any,<:AbstractArray}
n_components(mesh) = _mesh_dim(mesh)
n_components(::SurfaceMesh) = 3

_index_capacity_error(::Type{TI}, what) where TI = ArgumentError(
    "$what does not fit the mesh integer type $TI; read the mesh with integer_type=Int64")
_check_index_capacity(::Type{TI}, n, what) where TI =
    n <= typemax(TI) || throw(_index_capacity_error(TI, "$what ($n)"))

# a checked integer conversion failing while a narrow-index mesh is built means the index type is too narrow
function _with_index_capacity(f, ::Type{TI}) where TI
    try
        f()
    catch e
        TI === Int64 || !(e isa InexactError || e isa OverflowError) ? rethrow() :
            throw(_index_capacity_error(TI, "a mesh index or count ($(sprint(showerror, e)))"))
    end
end

# Boundary faces store their owner cell twice: every mesh reader sets ownerCells this way
# (UNV2, UNV3, FoamMesh), and the MPI path must do the same for processor faces.
is_boundary(ownerCells::SVector{2,<:Integer}) = ownerCells[1] == ownerCells[2]
is_boundary(face::Union{Face2D,Face3D}) = is_boundary(face.ownerCells)

# Laplacian face coefficient: norm(((Sf.Sf)/(Sf.e))*e)/delta reduces to area/(|normal.e|*delta).
# Boundary faces keep area/delta (delta is already the wall distance of the cell centre there).
_gDiff(ownerCells, normal, e, area, delta) =
    is_boundary(ownerCells) ? (delta > zero(delta) ? area/delta : zero(delta)) : orthogonal_coefficient(normal, e, area, delta)

# A/(|n⋅e|δ), the implicit Laplacian coefficient of a face between two cells
@inline function orthogonal_coefficient(normal, e, area, delta)
    # not ⋅: StaticArrays' @simd dot fuses or not by call site and flags (--check-bounds), so a mesh read back differed
    ne = fma(normal[3], e[3], fma(normal[2], e[2], normal[1]*e[1]))
    den = abs(ne)*delta
    den > zero(den) ? area/den : zero(den)
end

_gDiff(face::Union{Face2D,Face3D}) =
    _gDiff(face.ownerCells, face.normal, face.e, face.area, face.delta)

face_gDiff_coefficients(faces) = _gDiff.(faces)

# boundary faces grouped by owner cell (cells ascending, faces ascending within a cell): kernels
# adding boundary contributions run one work item per cell over its faces, so each cell sums them
# in serial face order whatever the thread count (atomic face loops sum in arrival order)
function boundary_cell_faces(boundary_cellsID::AbstractVector{I}) where I<:Integer
    owners = Array(boundary_cellsID)
    ncells = length(unique(owners))
    cells, ranges = Vector{I}(undef, ncells), Vector{UnitRange{I}}(undef, ncells)
    faces = Vector{I}(undef, length(owners))
    boundary_cell_faces!(cells, ranges, faces, owners)
    _like(boundary_cellsID, cells), _like(boundary_cellsID, ranges), _like(boundary_cellsID, faces)
end

# fills the grouping in place (reordering renumbers the cells but keeps the counts)
function boundary_cell_faces!(cells, ranges, faces, owners)
    I = eltype(faces)
    perm = sortperm(owners; alg=MergeSort) # stable: faces stay ascending within a cell
    j = 0
    for (k, f) ∈ enumerate(perm)
        faces[k] = f
        cell = owners[f]
        if j == 0 || cells[j] != cell
            j += 1
            cells[j] = cell
            ranges[j] = UnitRange{I}(k, k)
        else
            ranges[j] = UnitRange{I}(first(ranges[j]), k)
        end
    end
    j == length(cells) || throw(ArgumentError("boundary cell count changed"))
    cells, ranges, faces
end

# `f` of the lists of the faces of each cell with those on the boundary after the interior ones, and of what is derived from
# them; the entries outside the ranges of `cells` are not read, so the lists of a mesh may be given
function _with_outer_faces(f, cells, cell_faces, cell_neighbours, cell_nsign, boundary_cellsID)
    cells, grouping = _soa(cells), boundary_cell_faces(boundary_cellsID)
    interior, faces, neighbours, signs = map(Array, (cells.faces_range, cell_faces, cell_neighbours, cell_nsign))
    boundary_cells, boundary_ranges, boundary_faces = map(Array, grouping)
    n = sum(length, interior; init=0) + length(boundary_faces)
    F, N, S = similar(faces, n), similar(neighbours, n), Vector{Int8}(undef, n)
    ranges, sides = similar(interior), similar(interior)
    k, b = 0, 1
    for (i, r) ∈ enumerate(interior)
        start = k + 1
        for j ∈ r
            k += 1
            F[k], N[k], S[k] = faces[j], neighbours[j], signs[j]
        end
        ranges[i] = typeof(r)(start, k)
        if b <= length(boundary_cells) && boundary_cells[b] == i
            for j ∈ boundary_ranges[b]
                k += 1
                F[k], N[k], S[k] = boundary_faces[j], i, 1
            end
            b += 1
        end
        sides[i] = typeof(r)(start, k)
    end
    ranges, F, N, S, sides = map(x -> _like(boundary_cellsID, x), (ranges, F, N, S, sides))
    f(CellArrays(cells.centre, cells.volume, cells.nodes_range, ranges), F, N, S, grouping..., sides)
end

# NEW SECTION: the faces of a cell, in a kernel

"""
    faces_around(mesh)

The faces of each cell for a loop over the cells: `for (f, s) ∈ around[i]` visits the faces `f` of cell `i`, interior ones first and then those on the
boundary, each list in face order, with `s = 1` where the normal of `f` points out of the cell and `-1` where it points into it. A ghost cell of a distributed
mesh has some of its faces only.

```julia
around, V = faces_around(mesh), mesh.cells.volume
foreach_cell(divF) do i
    outflow = zero(divF[i])
    for (f, s) ∈ around[i]
        outflow += s*F[f]
    end
    divF[i] = outflow/V[i]
end
```
"""
faces_around(mesh) = FacesAround(mesh.cell_sides, mesh.cell_faces, mesh.cell_nsign)
struct FacesAround{R,F,S}
    ranges::R
    faces::F
    signs::S
end
Adapt.@adapt_structure FacesAround
Base.@propagate_inbounds Base.getindex((; ranges, faces, signs)::FacesAround, i) = FacesOfCell(ranges[i], faces, signs)

struct FacesOfCell{R,F,S}
    range::R
    faces::F
    signs::S
end
Base.length(o::FacesOfCell) = length(o.range)
Base.eltype(::Type{FacesOfCell{R,F,S}}) where {R,F,S} = Tuple{eltype(F),eltype(S)}
@inline function Base.iterate((; range, faces, signs)::FacesOfCell, state...)
    next = iterate(range, state...)
    next === nothing && return nothing
    k, state = next
    @inbounds (faces[k], signs[k]), state
end

# the cells around each node, ascending: (cells, range of each node in it)
function cells_of_nodes(cell_nodes::Vector{TI}, cell_nodes_range, nnodes) where TI
    count = zeros(TI, nnodes)
    foreach(r -> foreach(n -> count[n] += one(TI), view(cell_nodes, r)), cell_nodes_range)
    stops = cumsum(count)
    ranges = UnitRange{TI}.(stops .- count .+ one(TI), stops)
    cells, cursor = Vector{TI}(undef, isempty(stops) ? 0 : last(stops)), stops .- count
    for (c, r) ∈ enumerate(cell_nodes_range), n ∈ view(cell_nodes, r)
        cells[cursor[n] += one(TI)] = c
    end
    cells, ranges
end

# per item of 1:n, one item standing for all those `pairs` join
function joined(n, pairs)
    root = collect(1:n)
    find(a) = root[a] == a ? a : (root[a] = find(root[a]))
    foreach(((a, b, _...),) -> root[find(a)] = find(b), pairs)
    find.(1:n)
end

# the rotation of each item of `links`, (a, b, R) with R from the axes of a to those of b, to the axes of `root[a]`, the item
# standing for it, and, by root, the turn whose four powers average a value over the copies of a sector that meet at the axis,
# where the links do not close
function turns_to_root(root, links::Vector{Tuple{Int,Int,M}}) where M
    next = Dict{Int,Vector{Tuple{Int,M}}}()
    for (a, b, R) ∈ links
        push!(get!(next, a, Tuple{Int,M}[]), (b, R'))
        push!(get!(next, b, Tuple{Int,M}[]), (a, R))
    end
    to_root, quarter, seen = fill(one(M), length(root)), fill(one(M), length(root)), falses(length(root))
    for r ∈ unique(root[a] for a ∈ keys(next))
        seen[r], todo = true, [r]
        while !isempty(todo)
            a = pop!(todo)
            for (b, R) ∈ next[a]
                Q = to_root[a]*R
                if !seen[b]
                    seen[b], to_root[b] = true, Q
                    push!(todo, b)
                elseif norm(Q - to_root[b]) > 1e-4
                    quarter[r] = _quarter_turn(Q*to_root[b]')
                end
            end
        end
    end
    to_root, quarter
end
# a vector or tensor averaged over the powers of the rotation L is that over a quarter turn about its axis n, unless L is a
# half turn: L + Lᵀ - (tr L - 1) I = 2(1 - cos θ) n nᵀ
function _quarter_turn(L::SMatrix{3,3,F}) where F
    tr(L) < -1 + 1e-4 && return L
    N = L + L' - (tr(L) - 1)*I
    SMatrix{3,3,F}(_rotation(normalize(SVector{3,Float64}(N[:, argmax(diag(N))])), pi/2))
end

_like(::Array, x::Array) = x
_like(a, x) = copyto!(similar(a, eltype(x), length(x)), x)

update_face_gDiff!(mesh) = (mesh.face_gDiff .= _gDiff.(mesh.faces); mesh)

# Internal face properties from distance vectors: C1F1/C2F1 = cell1/cell2 centre to face centre,
# C1C2 = cell1 centre to cell2 centre
weight_delta_e(C1F1, C2F1, C1C2, normal) = begin
    # weight = norm(C2F1)/(norm(C1F1) + norm(C2F1)) # face-distance based
    projection = C1C2⋅normal
    if isfinite(projection) && abs(projection) > eps(projection)
        wi = (C1F1⋅normal)/projection
        weight = one(wi) - wi # normal aligned interpolation weight
    else
        d1 = norm(C1F1)
        d2 = norm(C2F1)
        dsum = d1 + d2
        weight = dsum > zero(dsum) ? d2/dsum : oftype(dsum, 0.5)
    end
    delta = norm(C1C2)
    if delta > zero(delta)
        e = C1C2/delta
    else
        delta = norm(C1F1) + norm(C2F1) # fallback when cell centres coincide (degenerate cell)
        e = normal
    end
    delta = max(delta, eps(one(delta))) # keep delta > 0 for degenerate faces (area is 0 there)
    weight = clamp(weight, zero(weight), one(weight)) # keep interpolation weight physical on skewed cells
    return weight, delta, e
end

# Boundary face properties: delta = distance from the owner cell centre to the nearest point of the
# face (`boundary_distance`): (Cf - C)·n when the normal from C meets the face, the distance to the
# face edge on skewed cells, where (Cf - C)·n tends to zero; floored at 0.1% of |Cf - C|.
weight_delta_e(C1F1, normal, distance) = begin
    weight = one(eltype(C1F1))
    d = norm(C1F1)
    delta = max(distance, oftype(d, 0.001)*d)
    delta = max(delta, eps(one(delta))) # keep delta > 0 for degenerate faces (area is 0 there)
    return weight, delta, _to_face_centre(C1F1/delta, normal)
end
# d/δ of a boundary face: exactly its normal where the foot of the normal from the cell is the centre of the face, to the precision of the coordinates.
# Where that foot is outside the face δ is more than d⋅n, and the correction with the rest of d is not stable: it fades out as d⋅n falls from 0.8δ to 0.5δ
function _to_face_centre(e, normal)
    offset = norm(e - normal)
    offset <= sqrt(eps(typeof(offset))) || !isfinite(offset) ? normal : normal + clamp((e⋅normal - oftype(offset, 0.5))/oftype(offset, 0.3), zero(offset), one(offset))*(e - normal)
end

# Closest point to p on the segment from a to b
@inline function _closest_on_segment(p, a, b)
    ab = b - a
    l2 = ab⋅ab
    t = l2 > zero(l2) ? clamp(((p - a)⋅ab)/l2, zero(l2), one(l2)) : zero(l2)
    return a + t*ab
end

# Closest point to p on the triangle (a, b, c): the projection on the triangle's plane when it
# falls inside the triangle, otherwise the closest point of the nearest edge
@inline function _closest_on_triangle(p, a, b, c)
    n = (b - a) × (c - a)
    n2 = n⋅n
    if n2 > zero(n2)
        q = p - (((p - a)⋅n)/n2)*n
        inside = (((b - a) × (q - a))⋅n >= zero(n2)) &
            (((c - b) × (q - b))⋅n >= zero(n2)) & (((a - c) × (q - c))⋅n >= zero(n2))
        inside && return q
    end
    qab, qbc, qca = _closest_on_segment(p, a, b), _closest_on_segment(p, b, c), _closest_on_segment(p, c, a)
    dab, dbc, dca = norm(p - qab), norm(p - qbc), norm(p - qca)
    dab <= dbc && dab <= dca && return qab
    return dbc <= dca ? qbc : qca
end

# Distance from point p to a boundary face given by its nodes (`nIDs` into `nodes`) and centre:
# the smallest distance to the triangles that fan the face about its centre (3D faces)
function boundary_distance(nodes, nIDs, centre::SVector{3,TF}, p::SVector{3,TF}) where TF
    distance = typemax(TF)
    n_nodes = length(nIDs)
    @inbounds for i in 1:n_nodes
        inext = i == n_nodes ? 1 : i + 1
        q = _closest_on_triangle(p, centre, nodes[nIDs[i]].coords, nodes[nIDs[inext]].coords)
        distance = min(distance, norm(p - q))
    end
    return distance
end

# Distance from point p to the boundary edge from a to b (2D faces)
boundary_distance(a::SVector{3,TF}, b::SVector{3,TF}, p::SVector{3,TF}) where TF =
    norm(p - _closest_on_segment(p, a, b))

# Wall distance of the owner cell centre for the wall functions: the boundary face delta, the
# distance from the cell centre to the nearest point of the face (see `weight_delta_e`)
@inline wall_normal_distance(face::Union{Face2D,Face3D}) = face.delta

# Orientation from cell topology (exact for any closed cell), not from estimated centres.
# Returns (signs, ok): signs[i] = +1 if face i in stored order points out of the cell, else -1;
# ok = false when the faces do not close up. 2D: edges[i] = (a, b), outward along (b - a) × k.
function _outward_edge_signs(coords, edges)
    n = length(edges)
    signs = zeros(Int8, n)
    n >= 3 || return signs, false
    signs[1] = 1
    start, head = edges[1]
    @inbounds for _ in 2:n
        found = false
        for j in 2:n
            signs[j] == 0 || continue
            a, b = edges[j]
            if a == head
                signs[j] = 1; head = b; found = true; break
            elseif b == head
                signs[j] = -1; head = a; found = true; break
            end
        end
        found || return signs, false
    end
    head == start || return signs, false
    area2 = zero(eltype(coords[edges[1][1]]))
    @inbounds for j in 1:n
        a, b = signs[j] > 0 ? edges[j] : (edges[j][2], edges[j][1])
        pa, pb = coords[a], coords[b]
        area2 += pa[1]*pb[2] - pb[1]*pa[2]
    end
    area2 == zero(area2) && return signs, false
    area2 < zero(area2) && (signs .= -signs)
    return signs, true
end

# 3D: face_nodes[i] = node IDs of face i in stored order, area_vectors[i] its area vector (right-
# hand rule on that order) and centres[i] its centre. In a closed cell every edge belongs to two
# faces that traverse it in opposite directions when both point outwards.
function _outward_face_signs(face_nodes, area_vectors, centres)
    n = length(face_nodes)
    signs = zeros(Int8, n)
    n >= 4 || return signs, false
    signs[1] = 1
    stack = [1]
    @inbounds while !isempty(stack)
        f = pop!(stack)
        nf = face_nodes[f]; kf = length(nf)
        for i in 1:kf
            p = nf[i]; q = nf[i == kf ? 1 : i + 1]
            for g in 1:n
                g == f && continue
                ng = face_nodes[g]; kg = length(ng)
                for j in 1:kg
                    u = ng[j]; v = ng[j == kg ? 1 : j + 1]
                    s = (u == p && v == q) ? -signs[f] : (u == q && v == p) ? signs[f] : Int8(0)
                    s == 0 && continue
                    if signs[g] == 0
                        signs[g] = s; push!(stack, g)
                    elseif signs[g] != s
                        return signs, false # edge used inconsistently: not a closed manifold
                    end
                end
            end
        end
    end
    any(iszero, signs) && return signs, false
    p0 = centres[1]
    volume3 = zero(eltype(p0))
    @inbounds for i in 1:n
        volume3 += signs[i]*(area_vectors[i] ⋅ (centres[i] - p0))
    end
    volume3 == zero(volume3) && return signs, false
    volume3 < zero(volume3) && (signs .= -signs)
    return signs, true
end

# of the polygon through the n points `point(i)`, by the triangles they form with `apex`
@inline function area_vector(point::F, n, apex::SVector{3, TF}) where {F,TF<:Real}
    vector = zero(apex)
    for i in 1:n
        vector += ((point(i) - apex) × (point(i == n ? 1 : i + 1) - apex))/TF(2)
    end
    vector
end

function face_geometry(nodes, nIDs, apex::SVector{3, TF}) where {TF<:Real}
    n_nodes = length(nIDs)
    vector = area_vector(i -> (@inbounds nodes[nIDs[i]].coords), n_nodes, apex)
    area = norm(vector)
    normal = area > zero(TF) ? vector/area : SVector{3, TF}(0, 0, 0)
    centre_sum = SVector{3, TF}(0, 0, 0)
    projected_area = zero(TF)
    @inbounds for i in 1:n_nodes
        inext = i == n_nodes ? 1 : i + 1
        point = nodes[nIDs[i]].coords
        next_point = nodes[nIDs[inext]].coords
        triangle_vector = ((point - apex) × (next_point - apex))/TF(2)
        weight = triangle_vector ⋅ normal
        projected_area += weight
        centre_sum += weight*(apex + point + next_point)/TF(3)
    end
    centre = projected_area > floatmin(TF) ? centre_sum/projected_area : apex
    return normal, area, centre
end

# Function to prevent redundant CPU copy
function get_boundaries(boundaries::Array)
    return boundaries
end

# Function to copy from GPU to CPU
function get_boundaries(boundaries::AbstractGPUArray)
    # Copy boundaries to CPU
    boundaries_cpu = Array{eltype(boundaries)}(undef, length(boundaries))
    copyto!(boundaries_cpu, boundaries)
    return boundaries_cpu
end

"""
    pmin, pmax = bounding_box(mesh)

Return the corners of the axis-aligned box enclosing all mesh nodes as `SVector{3}`s of the
mesh float type. On a distributed mesh the box encloses the nodes of all ranks.
"""
function bounding_box(mesh::AbstractMesh)
    (; node_coords) = mesh
    F = float_type(mesh)
    inf = SVector{3,F}(typemax(F), typemax(F), typemax(F))
    pmin = reduce((a, b) -> min.(a, b), node_coords; init=inf)
    pmax = reduce((a, b) -> max.(a, b), node_coords; init=-inf)
    return pmin, pmax
end

# function total_boundary_faces(mesh::Mesh2{I,F}) where {I,F}
function total_boundary_faces(mesh::AbstractMesh)
    nbfaces = zero(_get_int(mesh))
    @inbounds for boundary ∈ get_boundaries(mesh.boundaries)
        nbfaces += length(boundary.IDs_range)
    end
    nbfaces
end

# Extract bundary index based on set name 
struct boundary_info{I<:Integer, S<:Symbol}
    ID::I
    Name::S
end
Adapt.@adapt_structure boundary_info

# Create LUT to map boudnary names to indices
function boundary_map(mesh)
    I = _get_int(mesh); S = Symbol
    boundary_map = boundary_info{I,S}[]

    mesh_temp = adapt(CPU(), mesh) # WARNING: Temp solution 

    for (i, boundary) in enumerate(mesh_temp.boundaries)
        push!(boundary_map, boundary_info{I,S}(i, boundary.name))
    end

    return boundary_map
end

function boundary_index(
    boundaries::Vector{boundary_info{TI, S}}, name::S
    ) where{TI<:Integer,S<:Symbol}
    for index in eachindex(boundaries)
        if boundaries[index].Name == name
            return boundaries[index].ID
        end
    end
end

# Accept boundaries on any backend; Symbols force a host-side search, so copy to CPU first
function boundary_index(boundaries::AbstractArray{<:Boundary}, name::Symbol)
    bs = get_boundaries(boundaries)
    for index ∈ eachindex(bs)
        if bs[index].name == name
            return index
        end
    end
end

# Convert mesh to float type TF, but only after a cheap representability check.
# Falls back to the original mesh (with a warning) if narrowing would be unsafe.
function convert_mesh_float(mesh::AbstractMesh, ::Type{TF}) where {TF<:Real}
    float_type(mesh) === TF && return mesh
    if TF === Float32 && !float32_representable(mesh)
        @warn "Mesh geometry is not reliably representable in Float32; keeping $(float_type(mesh)) mesh."
        return mesh
    end
    return _rebuild_mesh_float(mesh, TF)
end

function _rebuild_mesh_float(mesh::Mesh3, ::Type{TF}) where {TF<:Real}
    nodes = [Node(SVector{3,TF}(n.coords), n.cells_range) for n in mesh.nodes]
    cells = [Cell(SVector{3,TF}(c.centre), TF(c.volume), c.nodes_range, c.faces_range) for c in mesh.cells]
    faces = [Face3D(f.nodes_range, f.ownerCells, SVector{3,TF}(f.centre), SVector{3,TF}(f.normal),
                    SVector{3,TF}(f.e), TF(f.area), TF(f.delta), TF(f.weight)) for f in mesh.faces]
    Mesh3(cells, mesh.cell_nodes, mesh.cell_faces, mesh.cell_neighbours, mesh.cell_nsign,
          faces, mesh.face_nodes, mesh.boundaries, nodes, mesh.node_cells,
          mesh.boundary_cellsID, copy(mesh.cell_group), copy(mesh.groups), deepcopy(mesh.face_groups))
end

function _rebuild_mesh_float(mesh::Mesh2, ::Type{TF}) where {TF<:Real}
    nodes = [Node(SVector{3,TF}(n.coords), n.cells_range) for n in mesh.nodes]
    cells = [Cell(SVector{3,TF}(c.centre), TF(c.volume), c.nodes_range, c.faces_range) for c in mesh.cells]
    faces = [Face2D(f.nodes_range, f.ownerCells, SVector{3,TF}(f.centre), SVector{3,TF}(f.normal),
                    SVector{3,TF}(f.e), TF(f.area), TF(f.delta), TF(f.weight)) for f in mesh.faces]
    _embedded(Mesh2(cells, mesh.cell_nodes, mesh.cell_faces, mesh.cell_neighbours, mesh.cell_nsign,
          faces, mesh.face_nodes, mesh.boundaries, nodes, mesh.node_cells,
          mesh.boundary_cellsID, copy(mesh.cell_group), copy(mesh.groups), deepcopy(mesh.face_groups)), mesh, :)
end

# Cheap check: volumes/areas/deltas/weights finite & positive and length scales above Float32 spacing.
function float32_representable(mesh::AbstractMesh)
    _count_invalid_positive(c.volume for c in mesh.cells) == 0 || return false
    _count_invalid_positive(f.area for f in mesh.faces) == 0 || return false
    _count_invalid_positive(f.delta for f in mesh.faces) == 0 || return false
    count(!isfinite, mesh.face_gDiff) == 0 || return false
    count(f -> !isfinite(f.weight), mesh.faces) == 0 || return false

    max_coord = 0.0
    for node in mesh.nodes, coord in node.coords
        max_coord = max(max_coord, abs(Float64(coord)))
    end
    min_delta = Inf
    for face in mesh.faces
        delta = Float64(face.delta)
        isfinite(delta) && delta > 0 && (min_delta = min(min_delta, delta))
    end
    spacing = Float64(eps(Float32)) * max(max_coord, 1.0)
    return min_delta > 16 * spacing
end

function _count_invalid_positive(values)
    count(v -> !isfinite(v) || v <= zero(v), values)
end

# Static normalise function
function norm_static(arr, p = 2)
    sum = 0
    for i in eachindex(arr)
        val = (abs(arr[i]))^p
        sum += val
    end
    return sum^(1/p)
end

# the factor a mesh reader scales the coordinates by: `scale`, or the length of `unit` in metres (XCALibreUnitfulExt)
length_scale(::Nothing, scale) = scale
length_scale(unit, scale) = throw(ArgumentError("`unit=$unit` needs `using Unitful`; give `scale` otherwise"))

export wall_distance!
export AbstractWallDistance, MeshWave, Poisson

abstract type AbstractWallDistance end

"""
    MeshWave <: AbstractWallDistance

Geometric wall distance (default). Each cell carries the location of its nearest wall point
and the Euclidean distance to it. Cells touching a wall node start from the exact closest
point on the wall faces through their nodes; sweeps over the internal faces then let a cell
take a neighbour's wall point whenever that point is closer, until no cell changes. Each sweep only reads face
neighbours, so it runs unchanged on distributed meshes (one halo exchange per sweep) and the
result does not depend on the partitioning.

### Example
- `KOmegaSST(wall_distance=MeshWave())`
"""
struct MeshWave <: AbstractWallDistance end

"""
    Poisson(; iterations=1000, tolerance=1e-7) <: AbstractWallDistance

Wall distance from the solution φ of ∇²φ = -1 (φ = 0 on walls), y = -|∇φ| + √(|∇φ|² + 2φ).
It needs `solvers.y` and `schemes.y` in the configuration (or their `default`), and ends when the residual of φ is below
`tolerance`. Exact for a single plane wall, it
loses accuracy away from walls, e.g. upstream of a leading edge.

### Example
- `KOmegaSST(wall_distance=Poisson(iterations=2000))`
"""
Base.@kwdef struct Poisson <: AbstractWallDistance
    iterations::Int = 1000
    tolerance::Float64 = 1e-7
end

# config with the boundary conditions of y attached (used downstream, e.g. by the output writer)
function wall_distance_config(mesh, walls, config)
    BCs = wall_distance_BCs(mesh, walls, config)
    @set config.boundaries = (; config.boundaries..., y = Tuple(bind_patches(BCs, mesh)))
end

# wall_distance!(::Poisson, y, mesh, ...) solves a bound Equation: it is defined in Equations

function normal_distance!(y, phi, phiGrad)
    launch!(_normal_distance!, length(phi.values), y, phi, phiGrad)
end

function wall_distance_BCs(mesh, walls, config)
    names = map(b -> b.name, get_boundaries(mesh.boundaries))
    walls = Symbol.(walls)
    missing_walls = setdiff(walls, names)
    isempty(missing_walls) || error("Wall distance patches not found in mesh: $(Tuple(missing_walls)). Available patches: $(Tuple(names))")
    isempty(walls) && error("Wall distance needs at least one wall patch")
    empties = Set(names[patch_index(bc)] for bcs ∈ config.boundaries for bc ∈ bcs if out_of_plane(bc))
    connected = Set(Iterators.flatten(connected_patches(mesh)))
    Any[n ∈ walls ? Dirichlet(n, 0.0) : n ∈ empties ? Empty(n) : n ∈ connected ? Periodic(n) : Extrapolated(n) for n ∈ names]
end

@kernel function _normal_distance!(y, phi, phiGrad)
    i = @index(Global)

    gradMag_raw = norm(phiGrad[i])
    gradMag = isfinite(gradMag_raw) ? gradMag_raw : zero(gradMag_raw)
    radicand_raw = gradMag^2 + 2*phi.values[i]
    radicand = isfinite(radicand_raw) ? max(radicand_raw, zero(radicand_raw)) : zero(radicand_raw)
    y.values[i] = max(-gradMag + sqrt(radicand), zero(gradMag))
end

function wall_distance!(::MeshWave, y, mesh, walls, config)
    is_report_rank(mesh) && @info "Calculating wall distance (MeshWave)..."
    new_config = wall_distance_config(mesh, walls, config)

    origin = VectorField(mesh)
    y_new = ScalarField(mesh)
    origin_new = VectorField(mesh)
    seed_wall_points!(y, origin, mesh, walls)
    exchange!(mesh, (y, origin))

    sweeps = 0
    changed = true
    while changed
        sweeps += 1
        wall_point_sweep!(mesh, y_new, origin_new, y, origin)
        exchange!(mesh, (y_new, origin_new))
        changed = global_any(!same_values(y, y_new) || !same_values(origin, origin_new), mesh)
        copyto!(y.values, y_new.values)
        copyto!(origin.x.values, origin_new.x.values)
        copyto!(origin.y.values, origin_new.y.values)
        copyto!(origin.z.values, origin_new.z.values)
    end
    TF = value_type(mesh)
    global_any(any(==(typemax(TF)), y.values), mesh) &&
        error("MeshWave wall distance: some cells are not connected to a wall patch $(Tuple(walls))")
    is_report_rank(mesh) && @info "Wall distance converged in $sweeps sweeps"
    new_config
end

same_values(a::ScalarField, b::ScalarField) = a.values == b.values
same_values(a::VectorField, b::VectorField) =
    a.x.values == b.x.values && a.y.values == b.y.values && a.z.values == b.z.values

# Every cell touching a wall node starts from the exact closest point over the wall faces through
# its nodes; all other cells start unset (y = typemax). On a distributed mesh some of those faces
# belong to another rank: `remote_wall_faces` supplies them, so the seed is the same as on the
# undivided mesh. One pass on the host, copied to the backend.
function seed_wall_points!(y, origin, mesh, walls)
    TF = value_type(mesh)
    boundaries_cpu = get_boundaries(mesh.boundaries)
    cell_centre = Array(mesh.cell_centre)
    face_centre = Array(mesh.face_centre)
    face_nodes_range = Array(mesh.face_nodes_range)
    face_nodes = Array(mesh.face_nodes)
    node_coords = Array(mesh.node_coords)
    node_cells_range = Array(mesh.node_cells_range)
    node_cells = Array(mesh.node_cells)

    wall_names = collect(Symbol.(walls))
    wall_faces = Int[]
    for boundary ∈ boundaries_cpu
        boundary.name ∈ wall_names && append!(wall_faces, boundary.IDs_range)
    end

    # candidate wall faces (centre, node coordinates) and the local nodes they touch
    centres = eltype(node_coords)[]
    points = Vector{eltype(node_coords)}[]
    node_faces = Dict{Int,Vector{Int}}()
    for fID ∈ wall_faces
        push!(centres, face_centre[fID])
        push!(points, node_coords[face_nodes[face_nodes_range[fID]]])
        for n ∈ face_nodes[face_nodes_range[fID]]
            push!(get!(node_faces, n, Int[]), length(centres))
        end
    end
    remote = remote_wall_faces(mesh, wall_faces)
    if !isempty(remote)
        coord_node = Dict(node_coords[n] => n for n ∈ eachindex(node_coords))
        for (fc, pts) ∈ remote
            push!(centres, fc)
            push!(points, pts)
            for x ∈ pts
                n = get(coord_node, x, 0)
                n == 0 || push!(get!(node_faces, n, Int[]), length(centres))
            end
        end
    end

    n_cells = length(cell_centre)
    yv = fill(typemax(TF), n_cells)
    pv = fill(zero(eltype(cell_centre)), n_cells)
    for (n, faceIDs) ∈ node_faces, cID ∈ node_cells[node_cells_range[n]]
        c = cell_centre[cID]
        for k ∈ faceIDs
            p = closest_point_face(c, centres[k], eachindex(points[k]), points[k])
            d = norm(c - p)
            if closer(d, p, yv[cID], pv[cID])
                yv[cID] = d
                pv[cID] = p
            end
        end
    end
    copyto!(y.values, yv)
    copyto!(origin.x.values, getindex.(pv, 1))
    copyto!(origin.y.values, getindex.(pv, 2))
    copyto!(origin.z.values, getindex.(pv, 3))
    nothing
end

# Wall faces of other ranks that touch nodes shared with this rank, as (centre, node coordinates).
# Serial meshes have none; Distribute extends this for DistributedMesh.
remote_wall_faces(mesh, wall_faces) = Tuple{eltype(mesh.node_coords),Vector{eltype(mesh.node_coords)}}[]

# One Jacobi sweep: each cell keeps the closest of its own and its face neighbours' wall points, those across a
# connection moved to its side. Reads only the previous state, so the result does not depend on cell order or partitioning.
function wall_point_sweep!(mesh, y_new, origin_new, y, origin)
    (; cell_centre, cell_faces_range, cell_neighbours) = mesh
    foreach_cell(y_new) do i
        best = (y[i], origin[i])
        for j ∈ cell_faces_range[i]
            n = cell_neighbours[j]
            best = nearest(best, cell_centre[i], y[n], origin[n])
        end
        y_new[i], origin_new[i] = best
    end
    isempty(mesh.connections) && return nothing
    (; connections, faces, cells, boundary_cellsID, boundary_cells, boundary_cell_faces, boundary_cell_faces_range) = mesh
    foreach_face(boundary_cells) do b
        @inbounds begin
            i = boundary_cells[b]
            best = (y_new[i], origin_new[i])
            for k ∈ boundary_cell_faces_range[b]
                f = boundary_cell_faces[k]
                is_paired(connections.pair, f) || continue
                side = pair_side(connections, faces, cells, boundary_cellsID, f)
                n = local_index(other_cell(side))
                best = nearest(best, cell_centre[i], y[n], from_across(side, origin[n]))
            end
            y_new[i], origin_new[i] = best
        end
    end
end

# the closer to x of the best (distance, wall point) so far and the wall point p of a cell at distance d (typemax: unset)
@inline function nearest(best, x, d, p)
    d == typemax(d) && return best
    dp = norm(x - p)
    closer(dp, p, best...) ? (dp, p) : best
end

# strict order on (distance, point): equal distances are resolved by the point coordinates, so
# the chosen wall point is the same whatever order neighbours are visited in
@inline closer(d, p, dbest, pbest) =
    d < dbest || (d == dbest && (p[1] < pbest[1] || (p[1] == pbest[1] &&
        (p[2] < pbest[2] || (p[2] == pbest[2] && p[3] < pbest[3])))))

# Closest point to x on a wall face with centre fc and nodes node_coords[ids]: a segment for 2D
# meshes (two nodes), otherwise the polygon split into triangles about fc
function closest_point_face(x, fc, ids, node_coords)
    length(ids) == 2 && return closest_point_segment(x, node_coords[ids[1]], node_coords[ids[2]])
    best = node_coords[ids[1]]
    dbest = norm(x - best)
    for j ∈ eachindex(ids)
        a = node_coords[ids[j]]
        b = node_coords[ids[mod1(j + 1, length(ids))]]
        q = closest_point_triangle(x, fc, a, b)
        dq = norm(x - q)
        if dq < dbest
            dbest = dq
            best = q
        end
    end
    best
end

function closest_point_segment(x, a, b)
    ab = b - a
    t = clamp(((x - a)⋅ab)/(ab⋅ab), zero(eltype(ab)), one(eltype(ab)))
    a + t*ab
end

# Closest point on triangle (a, b, c) to x (Ericson, Real-Time Collision Detection, §5.1.5)
function closest_point_triangle(x, a, b, c)
    ab = b - a; ac = c - a; ax = x - a
    d1 = ab⋅ax; d2 = ac⋅ax
    (d1 ≤ 0 && d2 ≤ 0) && return a
    bx = x - b
    d3 = ab⋅bx; d4 = ac⋅bx
    (d3 ≥ 0 && d4 ≤ d3) && return b
    vc = d1*d4 - d3*d2
    (vc ≤ 0 && d1 ≥ 0 && d3 ≤ 0) && return a + d1/(d1 - d3)*ab
    cx = x - c
    d5 = ab⋅cx; d6 = ac⋅cx
    (d6 ≥ 0 && d5 ≤ d6) && return c
    vb = d5*d2 - d1*d6
    (vb ≤ 0 && d2 ≥ 0 && d6 ≤ 0) && return a + d2/(d2 - d6)*ac
    va = d3*d6 - d5*d4
    (va ≤ 0 && (d4 - d3) ≥ 0 && (d5 - d6) ≥ 0) && return b + (d4 - d3)/((d4 - d3) + (d5 - d6))*(c - b)
    denom = 1/(va + vb + vc)
    v = vb*denom; w = vc*denom
    a + ab*v + ac*w
end

# In-memory test meshes: the UNV builders' input made in memory, no mesh files.

_node2(nx, i, j) = (j - 1)*(nx + 1) + i
_node3(nx, ny, i, j, k) = ((k - 1)*(ny + 1) + (j - 1))*(nx + 1) + i

# deterministic interior node displacement (fractions of the cell size), zero on the boundary
_jitter(i, j, k=1) = (sin(12.9898i + 78.233j + 37.719k), sin(39.346i + 11.135j + 83.155k), sin(73.156i + 52.235j + 9.151k))

"""
    test_mesh_2d(nx=8, ny=8; lengths=(1.0, 1.0), origin=(0.0, 0.0), skew=0.0, jitter=0.0, cells=:quad, float_type=Float64, integer_type=Int32)

A 2D mesh of `nx`×`ny` quadrilaterals on [0, Lx]×[0, Ly] from `origin`, built in memory; `cells=:tri` splits
each into two triangles. `skew` shears the rows (x += skew*y: non-orthogonal faces); `jitter` moves
interior nodes by up to that fraction of the cell size (skewed, non-uniform cells). Patches
`:left`, `:right`, `:bottom`, `:top`.
"""
function test_mesh_2d(nx=8, ny=8; lengths=(1.0, 1.0), origin=(0.0, 0.0), skew=0.0, jitter=0.0, cells=:quad,
        float_type=Float64, integer_type=Int32)
    cells ∈ (:quad, :tri) || throw(ArgumentError("cells must be :quad or :tri, got :$cells"))
    TI = integer_type
    Lx, Ly = lengths
    dx, dy = Lx/nx, Ly/ny
    points = UNV2.Point{Float64}[]
    for j ∈ 1:ny+1, i ∈ 1:nx+1
        x, y = origin[1] + (i - 1)*dx, origin[2] + (j - 1)*dy
        if 1 < i < nx + 1 && 1 < j < ny + 1
            jx, jy, _ = _jitter(i, j)
            x += jitter*dx*jx; y += jitter*dy*jy
        end
        push!(points, UNV2.Point(SVector(x + skew*y, y, 0.0)))
    end
    n(i, j) = TI(_node2(nx, i, j))
    edges = (
        left   = [(n(1, j + 1), n(1, j)) for j ∈ 1:ny],
        right  = [(n(nx + 1, j), n(nx + 1, j + 1)) for j ∈ 1:ny],
        bottom = [(n(i, 1), n(i + 1, 1)) for i ∈ 1:nx],
        top    = [(n(i + 1, ny + 1), n(i, ny + 1)) for i ∈ 1:nx])
    elements = UNV2.Element{TI}[]
    groups = UNV2.BoundaryLoader{TI}[]
    for (g, name) ∈ enumerate(keys(edges))
        ids = TI[]
        for (a, b) ∈ edges[name]
            push!(elements, UNV2.Element(TI(length(elements) + 1), TI(2), TI[a, b])); push!(ids, length(elements))
        end
        push!(groups, UNV2.BoundaryLoader(String(name), TI(g), ids))
    end
    for j ∈ 1:ny, i ∈ 1:nx
        q = TI[n(i, j), n(i + 1, j), n(i + 1, j + 1), n(i, j + 1)]
        for c ∈ (cells === :quad ? (q,) : (q[[1, 2, 3]], q[[1, 3, 4]]))
            push!(elements, UNV2.Element(TI(length(elements) + 1), TI(length(c)), c))
        end
    end
    UNV2.build_mesh(points, elements, groups, TI, float_type)
end

"""
    test_mesh_3d(nx=6, ny=6, nz=6; lengths=(1.0, 1.0, 1.0), origin=(0.0, 0.0, 0.0), skew=0.0, jitter=0.0, cells=:hex, float_type=Float64, integer_type=Int32)

A 3D mesh of `nx`×`ny`×`nz` hexahedra on [0, Lx]×[0, Ly]×[0, Lz] from `origin`, built in memory; `cells=:tet`
splits each into six tetrahedra. `skew` and `jitter` as in [`test_mesh_2d`](@ref). Patches
`:left`, `:right` (x), `:bottom`, `:top` (y), `:back`, `:front` (z).
"""
function test_mesh_3d(nx=6, ny=6, nz=6; lengths=(1.0, 1.0, 1.0), origin=(0.0, 0.0, 0.0), skew=0.0, jitter=0.0, cells=:hex,
        float_type=Float64, integer_type=Int32)
    cells ∈ (:hex, :tet) || throw(ArgumentError("cells must be :hex or :tet, got :$cells"))
    TI = integer_type
    Lx, Ly, Lz = lengths
    dx, dy, dz = Lx/nx, Ly/ny, Lz/nz
    points = UNV3.Point{Float64,SVector{3,Float64}}[]
    for k ∈ 1:nz+1, j ∈ 1:ny+1, i ∈ 1:nx+1
        x, y, z = origin[1] + (i - 1)*dx, origin[2] + (j - 1)*dy, origin[3] + (k - 1)*dz
        if 1 < i < nx + 1 && 1 < j < ny + 1 && 1 < k < nz + 1
            jx, jy, jz = _jitter(i, j, k)
            x += jitter*dx*jx; y += jitter*dy*jy; z += jitter*dz*jz
        end
        push!(points, UNV3.Point(SVector(x + skew*y, y, z)))
    end
    n(i, j, k) = TI(_node3(nx, ny, i, j, k))
    cells === :tet && return _tet_mesh(points, nx, ny, nz, n, TI, float_type)
    quads = (
        left   = [TI[n(1, j, k), n(1, j, k + 1), n(1, j + 1, k + 1), n(1, j + 1, k)] for k ∈ 1:nz for j ∈ 1:ny],
        right  = [TI[n(nx + 1, j, k), n(nx + 1, j + 1, k), n(nx + 1, j + 1, k + 1), n(nx + 1, j, k + 1)] for k ∈ 1:nz for j ∈ 1:ny],
        bottom = [TI[n(i, 1, k), n(i + 1, 1, k), n(i + 1, 1, k + 1), n(i, 1, k + 1)] for k ∈ 1:nz for i ∈ 1:nx],
        top    = [TI[n(i, ny + 1, k), n(i, ny + 1, k + 1), n(i + 1, ny + 1, k + 1), n(i + 1, ny + 1, k)] for k ∈ 1:nz for i ∈ 1:nx],
        back   = [TI[n(i, j, 1), n(i, j + 1, 1), n(i + 1, j + 1, 1), n(i + 1, j, 1)] for j ∈ 1:ny for i ∈ 1:nx],
        front  = [TI[n(i, j, nz + 1), n(i + 1, j, nz + 1), n(i + 1, j + 1, nz + 1), n(i, j + 1, nz + 1)] for j ∈ 1:ny for i ∈ 1:nx])
    faces = UNV3.Face{TI,Vector{TI}}[]
    groups = UNV3.BoundaryElement{String,TI,Vector{TI}}[]
    for (g, name) ∈ enumerate(keys(quads))
        ids = TI[]
        for q ∈ quads[name]
            push!(faces, UNV3.Face(TI(length(faces) + 1), TI(4), q)); push!(ids, length(faces))
        end
        push!(groups, UNV3.BoundaryElement(String(name), TI(g), ids))
    end
    hexes = UNV3.Cell_UNV{TI,Vector{TI}}[]
    for k ∈ 1:nz, j ∈ 1:ny, i ∈ 1:nx
        push!(hexes, UNV3.Cell_UNV(TI(length(hexes) + 1), TI(8), TI[
            n(i, j, k), n(i + 1, j, k), n(i + 1, j + 1, k), n(i, j + 1, k),
            n(i, j, k + 1), n(i + 1, j, k + 1), n(i + 1, j + 1, k + 1), n(i, j + 1, k + 1)]))
    end
    UNV3.build_mesh(points, faces, hexes, groups, TI, float_type)
end

# Kuhn split of each hexahedron into six tetrahedra along its main diagonal: conforming between cells
const _KUHN_PATHS = ((1, 2, 3), (1, 3, 2), (2, 1, 3), (2, 3, 1), (3, 1, 2), (3, 2, 1))

function _tet_mesh(points, nx, ny, nz, n, TI, TF)
    cells = UNV3.Cell_UNV{TI,Vector{TI}}[]
    count = Dict{NTuple{3,TI},Int}()
    for k ∈ 1:nz, j ∈ 1:ny, i ∈ 1:nx, path ∈ _KUHN_PATHS
        v = [i, j, k]
        tet = TI[n(v...)]
        for axis ∈ path
            v[axis] += 1
            push!(tet, n(v...))
        end
        push!(cells, UNV3.Cell_UNV(TI(length(cells) + 1), TI(4), tet))
        for f ∈ ((1, 2, 3), (1, 2, 4), (1, 3, 4), (2, 3, 4))
            key = Tuple(sort(tet[collect(f)]))
            count[key] = get(count, key, 0) + 1
        end
    end
    ijk(id) = ((id - 1) % (nx + 1) + 1, ((id - 1) ÷ (nx + 1)) % (ny + 1) + 1, (id - 1) ÷ ((nx + 1)*(ny + 1)) + 1)
    on(f, axis, value) = all(id -> ijk(id)[axis] == value, f)
    planes = (left=(1, 1), right=(1, nx + 1), bottom=(2, 1), top=(2, ny + 1), back=(3, 1), front=(3, nz + 1))
    faces = UNV3.Face{TI,Vector{TI}}[]
    groups = UNV3.BoundaryElement{String,TI,Vector{TI}}[]
    boundary = sort!([f for (f, c) ∈ count if c == 1])
    for (g, name) ∈ enumerate(keys(planes))
        ids = TI[]
        for f ∈ boundary
            on(f, planes[name]...) || continue
            push!(faces, UNV3.Face(TI(length(faces) + 1), TI(3), collect(f))); push!(ids, length(faces))
        end
        push!(groups, UNV3.BoundaryElement(String(name), TI(g), ids))
    end
    UNV3.build_mesh(points, faces, cells, groups, TI, TF)
end

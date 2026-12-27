export surface_sum!, neighbour_sum!, reconstruct!

# NEW SECTION: sums over the faces of each cell

"""
    surface_sum!(g, result, mesh; op=+, init=zero, boundary=g, pair=nothing)

Reduces over the faces `f` of each cell `i`: `result[i] = op(…op(init(result[i]), g(f, s, i, j))…)`, with `s` the
sign that turns the normal of `f` out of `i` (`1` on a boundary face) and `j` the cell across (`i` on a boundary
face). A cell's interior faces come first, then its boundary faces, each in face order; `boundary`, when given, takes
the place of `g` on boundary faces, so the interior kernel holds none of its data (boundary conditions), and
`boundary=nothing` leaves them out (a face whose cell across is itself adds nothing to a `max`). `pair(side)`, when
given, takes that of `boundary` on the faces of `mesh.connections` (also with `boundary=nothing`), `side` the pair seen
from cell `i`; on a mesh with connections a sum whose `boundary` is not `g` needs it. `result` and
the values of `g` may be tuples, reduced elementwise (`op` too may be a tuple). No halo exchange.
"""
function surface_sum!(g::G, result, mesh; op::O=+, init::I=zero, boundary::B=g, pair=nothing) where {G,O,I,B}
    # init=zero reads result[i] for its type only: a dead load the compiler drops
    (; cells, cell_faces, cell_nsign, faces, boundary_cells, boundary_cell_faces_range, boundary_cell_faces) = mesh
    isnothing(pair) && boundary !== g && !isempty(mesh.connections) && throw(ArgumentError("surface_sum!: the mesh has " *
        "connections: give `pair`, the term of a face whose cell across is that of its pair"))
    launch!(_sum_cell_faces!, length(cells), result, g, op, init, cells.faces_range, cell_faces, cell_nsign,
        faces.ownerCells)
    isnothing(boundary) && isempty(mesh.connections) || launch!(_sum_patch_faces!, length(boundary_cells), result, _or_pair(pair, boundary, mesh), op, boundary_cells,
        boundary_cell_faces_range, boundary_cell_faces)
    result
end

_or_pair(::Nothing, boundary, mesh) = boundary
function _or_pair(pair::H, boundary::B, mesh) where {H,B}
    (; connections, faces, cells, boundary_cellsID) = mesh
    (f, s, i, j) -> is_paired(connections.pair, f) ? pair(pair_side(connections, faces, cells, boundary_cellsID, f)) :
        _boundary_term(boundary, f, s, i, j)
end
@inline _boundary_term(::Nothing, f, s, i, j) = nothing
@inline _boundary_term(boundary, f, s, i, j) = boundary(f, s, i, j)

# `op` and `init` are only passed on here: without a type parameter each cell would dispatch on them
@kernel inbounds=true function _sum_cell_faces!(result, g, op::O, init::I, ranges, cell_faces, cell_nsign, ownerCells) where {O,I}
    i = @index(Global)
    acc = _each(init, _value(result, i))
    for k ∈ ranges[i]
        f = cell_faces[k]
        c = ownerCells[f]
        acc = _each(op, acc, g(f, cell_nsign[k], i, ifelse(c[1] == i, c[2], c[1])))
    end
    _store!(result, i, acc)
end

@kernel inbounds=true function _sum_patch_faces!(result, g, op::O, boundary_cells, ranges, boundary_cell_faces) where O
    b = @index(Global)
    i = boundary_cells[b]
    acc = _value(result, i)
    for k ∈ ranges[b]
        v = g(boundary_cell_faces[k], one(Int8), i, i)
        v === nothing || (acc = _each(op, acc, v))
    end
    _store!(result, i, acc)
end

@inline _value(r::Tuple, i) = map(x -> x[i], r)
@inline _value(r, i) = r[i]
@inline _store!(r::Tuple, i, v) = (map((x, y) -> x[i] = y, r, v); nothing)
@inline _store!(r, i, v) = (r[i] = v; nothing)
@inline _each(f, x::Tuple) = map(f, x)
@inline _each(f, x) = f(x)
@inline _each(op::Tuple, a::Tuple, b::Tuple) = map((o, x, y) -> o(x, y), op, a, b)
@inline _each(op, a::Tuple, b::Tuple) = map(op, a, b)
@inline _each(op, a, b) = op(a, b)

"""
    neighbour_sum!(g, result, mesh; op=+, init=zero)

Reduces over the neighbours `j` of each cell `i`, those across a connection included, as `surface_sum!`:
`result[i] = op(…op(init(result[i]), g(d, i, j))…)`, with `d` from the centre of `i` to the centre of their face.
"""
function neighbour_sum!(g::G, result, mesh; op=+, init=zero) where G
    (; faces, cells) = mesh
    offset(f, i) = faces.centre[f] - cells.centre[i]
    surface_sum!((f, s, i, j) -> g(offset(f, i), i, j), result, mesh; op, init, boundary=nothing,
        pair=side -> (i = own_cell(side); g(offset(_own_face(side), i), i, other_cell(side))))
end

"""
    pair_sum!(g, result, mesh; op=+)

`result[i] = op(result[i], g(side))` over the faces of each cell `i` on a connection, `side` the pair seen from the cell.
"""
function pair_sum!(g::G, result, mesh; op::O=+) where {G,O}
    (; boundary_cells, boundary_cell_faces_range, boundary_cell_faces) = mesh
    isempty(mesh.connections) || launch!(_sum_patch_faces!, length(boundary_cells), result, _or_pair(g, nothing, mesh), op,
        boundary_cells, boundary_cell_faces_range, boundary_cell_faces)
    result
end

# NEW SECTION: cell vectors from face fluxes

"""
    reconstruct!(mesh, U, flux, moments=(SymmetricTensorField(mesh), VectorField(mesh)))

The cell vectors `U` whose face components best fit the face flux `flux` (least squares over every face of a cell):
`(Σ_f |S_f| n_f n_fᵀ) U = Σ_f flux_f n_f`. On a 2D mesh the in-plane system is solved and U_z = 0; a cell whose
system is singular gets zero. `moments` holds the two sums and may be shared by several reconstructions. On a
distributed mesh the ghost cells take their owners' `U`.
"""
function reconstruct!(mesh, U, flux, moments=(SymmetricTensorField(mesh), VectorField(mesh)))
    A, n = mesh.faces.area, mesh.faces.normal
    surface_sum!((f, s, i, j) -> (A[f]*(n[f]*n[f]'), flux[f]*n[f]), moments, mesh)
    M, b = moments
    dims = Val(_mesh_dim(mesh))
    foreach_cell(i -> U[i] = _least_squares(M[i], b[i], dims), U)
    exchange!(mesh, U) # a ghost's face list is partial
    nothing
end

# the solution of M u = b, zero where M is singular to the precision of its diagonal
function _least_squares(M, b, ::Val{3})
    s = max(abs(M[1, 1]), abs(M[2, 2]), abs(M[3, 3]))
    abs(det(M)) > eps(eltype(M))*s^3 ? M\b : zero(b)
end

function _least_squares(M, b, ::Val{2})
    M2, b2 = SMatrix{2,2}(M[1, 1], M[1, 2], M[1, 2], M[2, 2]), SVector(b[1], b[2])
    s = max(abs(M[1, 1]), abs(M[2, 2]))
    u = abs(det(M2)) > eps(eltype(M))*s^2 ? M2\b2 : zero(b2)
    SVector(u[1], u[2], zero(eltype(u)))
end

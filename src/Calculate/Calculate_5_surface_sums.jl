export surface_sum!, neighbour_sum!, reconstruct!, Reconstruction

# NEW SECTION: sums over the faces of each cell

"""
    surface_sum!(g, result, mesh; op=+, init=zero, boundary=as inside, pair=nothing, last=(sum, i) -> sum)

The loop over the faces of each cell for a sum that needs the cell across: `result[i] = last(op(…op(init(result[i]), g(f, s, i, j))…), i)`, with `s` the
sign that turns the normal of `f` out of `i` (`1` on a boundary face) and `j` the cell across (`i` on a boundary
face). The order is that of [`faces_around`](@ref). `boundary`, when given, takes the place of `g` on boundary faces and
`boundary=nothing` leaves them out (a face whose cell across is itself adds nothing to a `max`). `pair(side)`, when
given, takes that of `boundary` on the faces of `mesh.connections` (also with `boundary=nothing`), `side` the pair seen
from cell `i`; on a mesh with connections a sum with `boundary` needs it. `result` and
the values of `g` may be tuples, reduced elementwise (`op` too may be a tuple). No halo exchange.
"""
function surface_sum!(g::G, result, mesh; op::O=+, init::I=zero, boundary::B=AsInside(), pair=nothing, last::L=_as_summed) where {G,O,I,B,L}
    isnothing(pair) && !(boundary isa AsInside) && !isempty(mesh.connections) && throw(ArgumentError("surface_sum!: the mesh has " *
        "connections: give `pair`, the term of a face whose cell across is that of its pair"))
    # a call for each: one variable for the two would have the type of neither
    isnothing(pair) || isempty(mesh.connections) || return _sum_faces!(g, result, mesh, op, init, last, _or_pair(pair, boundary isa AsInside ? g : boundary, mesh))
    _sum_faces!(g, result, mesh, op, init, last, boundary)
end
function _sum_faces!(g::G, result, mesh, op::O, init::I, last::L, boundary::B) where {G,O,I,L,B}
    (; cell_sides, cell_faces, cell_nsign, cell_neighbours) = mesh
    ranges, outer = boundary isa AsInside ? (cell_sides, nothing) : (mesh.cell_faces_range, boundary)
    # init=zero reads result[i] for its type only: a dead load the compiler drops
    foreach_cell(_first(result)) do i
        @inbounds begin
            acc, r = _each(init, _value(result, i)), ranges[i]
            for k ∈ r
                acc = _each(op, acc, g(cell_faces[k], cell_nsign[k], i, cell_neighbours[k]))
            end
            _store!(result, i, last(_add_outer(outer, op, acc, i, r, cell_sides[i], cell_faces), i))
        end
    end
    result
end
@inline _as_summed(sum, i) = sum
struct AsInside end # a boundary face is a face as the others
_first(r::Tuple) = first(r)
_first(r) = r

# with the terms `g` of the boundary faces of cell i, those of `side` after its interior ones
@inline _add_outer(::Nothing, op, acc, i, interior, side, faces) = acc
@inline function _add_outer(g, op, acc, i, interior, side, faces)
    @inbounds for k ∈ first(side)+length(interior):Base.last(side)
        v = g(faces[k], one(Int8), i, i)
        v === nothing || (acc = _each(op, acc, v))
    end
    acc
end

function _or_pair(pair::H, boundary::B, mesh) where {H,B}
    (; connections, faces, cells, boundary_cellsID) = mesh
    (f, s, i, j) -> is_paired(connections.pair, f) ? pair(pair_side(connections, faces, cells, boundary_cellsID, f)) :
        _if_given(boundary, f, s, i, j)
end
@inline _if_given(::Nothing, args...) = nothing
@inline _if_given(term, f, s, i, j) = term(f, s, i, j)

# over the members of tuples by recursion: through the closure of a `map` a GPU keeps the values in memory (up to 4 times slower)
@inline _value(r, i) = r[i]
@inline _value(r::Tuple{}, i) = ()
@inline _value(r::Tuple, i) = (_value(first(r), i), _value(Base.tail(r), i)...)
@inline _store!(r, i, v) = (r[i] = v; nothing)
@inline _store!(r::Tuple{}, i, v::Tuple{}) = nothing
@inline _store!(r::Tuple, i, v::Tuple) = (_store!(first(r), i, first(v)); _store!(Base.tail(r), i, Base.tail(v)))
@inline _each(f, x) = f(x)
@inline _each(f, x, y) = f(x, y)
@inline _each(f, ::Tuple{}) = ()
@inline _each(f, ::Tuple{}, ::Tuple{}) = ()
@inline _each(f, x::Tuple) = (_each(_own(f), first(x)), _each(_rest(f), Base.tail(x))...)
@inline _each(f, x::Tuple, y::Tuple) = (_each(_own(f), first(x), first(y)), _each(_rest(f), Base.tail(x), Base.tail(y))...)
@inline _own(f) = f
@inline _own(fs::Tuple) = first(fs)
@inline _rest(f) = f
@inline _rest(fs::Tuple) = Base.tail(fs)

"""
    neighbour_sum!(g, result, mesh; op=+, init=zero, last=(sum, i) -> sum)

Reduces over the neighbours `j` of each cell `i`, those across a connection included, as `surface_sum!`:
`result[i] = last(op(…op(init(result[i]), g(d, i, j))…), i)`, with `d` from the centre of `i` to the centre of their face.
"""
function neighbour_sum!(g::G, result, mesh; op=+, init=zero, last=_as_summed) where G
    (; faces, cells) = mesh
    offset(f, i) = faces.centre[f] - cells.centre[i]
    surface_sum!((f, s, i, j) -> g(offset(f, i), i, j), result, mesh; op, init, last, boundary=nothing,
        pair=side -> (i = own_cell(side); g(offset(_own_face(side), i), i, other_cell(side))))
end

"""
    pair_sum!(g, result, mesh; op=+)

`result[i] = op(result[i], g(side))` over the faces of each cell `i` on a connection, `side` the pair seen from the cell.
"""
function pair_sum!(g::G, result, mesh; op::O=+) where {G,O}
    isempty(mesh.connections) && return result
    (; boundary_cells, cell_faces_range, cell_sides, cell_faces) = mesh
    term = _or_pair(g, nothing, mesh)
    foreach_cell(boundary_cells) do b
        @inbounds begin
            i = boundary_cells[b]
            _store!(result, i, _add_outer(term, op, _value(result, i), i, cell_faces_range[i], cell_sides[i], cell_faces))
        end
    end
    result
end

# NEW SECTION: cell vectors from face fluxes

"""
    Reconstruction(mesh; region=nothing)
    reconstruct!(r::Reconstruction, U, flux)

The cell vectors `U` whose face components best fit the face flux `flux` (least squares over every face of a cell):
`(Σ_f |S_f| n_f n_fᵀ) U = Σ_f flux_f n_f`. On a 2D mesh the in-plane system is solved and U_z = 0; a cell whose
system is singular gets zero. `r` holds the inverse of the sum on the left, of the mesh only and made again with the geometry
of `region`. On a distributed mesh the ghost cells take their owners' `U`.
"""
struct Reconstruction{M,T}
    mesh::M
    inverse::T
end
function Reconstruction(mesh; region=nothing)
    M, A, n, dims, around = SymmetricTensorField(mesh), mesh.faces.area, mesh.faces.normal, Val(_mesh_dim(mesh)), faces_around(mesh)
    inverse!() = foreach_cell(M) do i
        sum = @inbounds zero(M[i])
        @inbounds for (f, s) ∈ around[i]
            sum += A[f]*(n[f]*n[f]')
        end
        @inbounds M[i] = _inverse(sum, dims)
    end
    isnothing(region) ? inverse!() : on_geometry!(region, inverse!)
    Reconstruction(mesh, M)
end
function reconstruct!((; mesh, inverse)::Reconstruction, U, flux)
    n, around = mesh.faces.normal, faces_around(mesh)
    foreach_cell(U) do i
        sum = @inbounds zero(U[i])
        @inbounds for (f, s) ∈ around[i]
            sum += flux[f]*n[f]
        end
        @inbounds U[i] = inverse[i]*sum
    end
    exchange!(mesh, U) # a ghost's face list is partial
    nothing
end

# M⁻¹ in the directions of the mesh, zero where M is singular to the precision of its diagonal
function _inverse(M, ::Val{3})
    s = max(abs(M[1, 1]), abs(M[2, 2]), abs(M[3, 3]))
    abs(det(M)) > eps(eltype(M))*s^3 ? inv(M) : zero(M)
end
function _inverse(M, ::Val{2})
    a, b, d = M[1, 1], M[1, 2], M[2, 2]
    D, s, o = a*d - b*b, max(abs(a), abs(d)), zero(a)
    abs(D) > eps(eltype(M))*s^2 ? typeof(M)(d/D, -b/D, o, -b/D, a/D, o, o, o, o) : zero(M)
end

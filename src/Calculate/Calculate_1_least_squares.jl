export least_squares!

# Cell gradient from min Σ_f w_f (φ_f - φ_P - ∇φ·d_f)², d_f from the cell centre to the
# neighbour centre (internal, a connection's cell across) or face centre (boundary, face value). The inverse of G = Σ w d dᵀ
# is built once per Grad and kept in Grad.correctors; vector fields give ∇ψ[a,b] = ∂ψ_a/∂x_b.

struct LSQGeometry{T} # G⁻¹ per cell, a SymmetricTensorField
    Ginv::T
end
Adapt.@adapt_structure LSQGeometry

_lsq_geometry(mesh, region) = (g = LSQGeometry(SymmetricTensorField(mesh)); on_geometry!(region, () -> _lsq_geometry!(g.Ginv, mesh)); g)

@inline _lsq_weight(d2::T) where T = d2 > zero(T) ? inv(d2) : zero(T)

# w d dᵀ of an offset d of weight 1/|d|²
@inline _lsq_square(d) = _lsq_weight(d ⋅ d)*(d*d')
# a pair's offset or jump v, seen from its owning cell, seen from this side's cell
@inline _from_side(s, v) = s.owning ? v : -v

function _lsq_geometry!(G, mesh)
    (; cells, faces, connections, boundary_cellsID) = mesh
    boundary(f, s, i, j) = _lsq_square(is_paired(connections.pair, f) ?
        (side = pair_side(connections, faces, cells, boundary_cellsID, f); _from_side(side, side.face.dPN)) :
        faces.centre[f] - cells.centre[i])
    surface_sum!((f, s, i, j) -> _lsq_square(cells.centre[j] - cells.centre[i]), G, mesh; boundary)
    foreach_cell(i -> G[i] = _lsq_inverse(G[i]), G)
    G
end

# Directions without data (2D meshes) are removed so G stays invertible. Slivers (nearly collinear neighbours) give a
# noisy gradient along the poorly sampled direction: not regularised, as a shift of G would also bias the exactness for
# linear fields.
@inline function _lsq_inverse(G::SMatrix{3,3,TF}) where TF
    tol = TF(100)*eps(TF)*tr(G)
    inv(G + Diagonal(SVector(G[1,1] <= tol, G[2,2] <= tol, G[3,3] <= tol)))
end

# NEW SECTION: gradients

least_squares!(grad::Grad{LeastSquares}, phif, phi, skip=()) = _least_squares!(grad, FaceJump(phi, phif), skip)

# G⁻¹ Σ w J_f dᵀ over a cell's faces but the `skip` face ranges: the gradient whose face differences fit the jumps J
# (∇ψ[a,b] = ∂ψ_a/∂x_b for a vector ψ)
function _least_squares!(grad, J, skip=())
    (; mesh, result) = grad
    (; cells, faces, connections, boundary_cellsID) = mesh
    read_ghosts!(mesh, J)
    boundary(f, s, i, j) = if is_paired(connections.pair, f)
        side = pair_side(connections, faces, cells, boundary_cellsID, f)
        _lsq_term(_from_side(side, jump(J, side.face)), _from_side(side, side.face.dPN))
    else
        t = _lsq_term(boundary_jump(J, f, i), faces.centre[f] - cells.centre[i])
        _in(f, skip) ? zero(t) : t
    end
    surface_sum!(result, mesh; boundary) do f, s, i, j
        _lsq_term(jump(J, (; id=f, P=i, N=j)), cells.centre[j] - cells.centre[i])
    end
    Ginv = grad.correctors.Ginv
    foreach_cell(i -> result[i] = _lsq_solve(Ginv[i], result[i]), result)
    exchange!(mesh, result)
    nothing
end

@inline _lsq_term(J::Number, d) = _lsq_weight(d ⋅ d)*J*d
@inline _lsq_term(J::AbstractVector, d) = _lsq_weight(d ⋅ d)*(J*d')
@inline _lsq_solve(Ginv, r::AbstractVector) = Ginv*r
@inline _lsq_solve(Ginv, r::AbstractMatrix) = r*Ginv

@inline _in(fID, ::Tuple{}) = false
@inline _in(fID, ranges::Tuple) = fID ∈ first(ranges) || _in(fID, Base.tail(ranges))

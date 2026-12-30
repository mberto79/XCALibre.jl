export least_squares!

# Cell gradient from min Σ_f w_f (φ_f - φ_P - ∇φ·d_f)², d_f from the cell centre to the
# neighbour centre (internal, a connection's cell across) or face centre (boundary, face value). The inverse of G = Σ w d dᵀ
# is built once per Grad and kept in Grad.correctors; vector fields give ∇ψ[a,b] = ∂ψ_a/∂x_b.

struct LSQGeometry{T} # G⁻¹ per cell, a SymmetricTensorField
    Ginv::T
end
Adapt.@adapt_structure LSQGeometry

# `open`: the faces of boundary conditions that leave the value open, not fitted
_lsq_geometry(mesh, region, open=()) = (g = LSQGeometry(SymmetricTensorField(mesh)); on_geometry!(region, () -> _lsq_geometry!(g.Ginv, mesh, open)); g)

function _lsq_geometry!(G, mesh, open)
    (; cells, faces) = mesh
    boundary(f, s, i, j) = (S = lsq_square(faces.centre[f] - cells.centre[i]); _in(f, open) ? zero(S) : S)
    pair(side) = to_side(side, lsq_square(side.face.dPN))
    surface_sum!((f, s, i, j) -> lsq_square(cells.centre[j] - cells.centre[i]), G, mesh; boundary, pair, last=(S, i) -> lsq_inverse(S))
end

# NEW SECTION: gradients

least_squares!(grad::Grad{LeastSquares}, phif, phi, skip=()) = _least_squares!(grad, FaceJump(phi, phif), skip)

# G⁻¹ Σ w J_f dᵀ over a cell's faces but the `skip` face ranges: the gradient whose face differences fit the jumps J
# (∇ψ[a,b] = ∂ψ_a/∂x_b for a vector ψ)
_least_squares!(grad, J, skip=()) = (_fit!(destination(grad), grad, J, skip); exchange!(grad))
_fit!(G, grad, J, skip) = (read_ghosts!(grad.mesh, J); _fit_loop!(G, grad, evaluated(J), skip))
function _fit_loop!(G, grad, J, skip)
    (; mesh) = grad
    (; cells, faces) = mesh
    Ginv = grad.correctors.Ginv
    function boundary(f, s, i, j)
        t = lsq_term(boundary_jump(J, f, i), faces.centre[f] - cells.centre[i])
        _in(f, skip) ? zero(t) : t
    end
    # J d is the same from either side
    pair(side) = to_side(side, lsq_term(jump(J, side.face), side.face.dPN))
    surface_sum!(G, mesh; boundary, pair, last=(sum, i) -> lsq_solve(Ginv[i], sum)) do f, s, i, j
        lsq_term(jump(J, (; id=f, P=i, N=j, side=s)), cells.centre[j] - cells.centre[i])
    end
end

@inline _in(fID, ::Tuple{}) = false
@inline _in(fID, ranges::Tuple) = fID ∈ first(ranges) || _in(fID, Base.tail(ranges))

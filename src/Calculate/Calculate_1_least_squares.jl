export least_squares!

# Cell gradient from min Σ_f w_f (φ_f - φ_P - ∇φ·d_f)², d_f from the cell centre to the
# neighbour centre (internal) or face centre (boundary, face value). The inverse of G = Σ w d dᵀ
# is built once per Grad and kept in Grad.correctors; vector fields give ∇ψ[a,b] = ∂ψ_a/∂x_b.

struct LSQGeometry{T} # G⁻¹ per cell, a SymmetricTensorField
    Ginv::T
end
Adapt.@adapt_structure LSQGeometry

_lsq_geometry(mesh) = LSQGeometry(SymmetricTensorField(mesh))

@inline _lsq_weight(d2::T) where T = d2 > zero(T) ? inv(d2) : zero(T)

# the offset d from the centre of cell i to that of j, or to the centre of face f on a boundary face (i == j), and its
# weight 1/|d|²
@inline function lsq_offset(cells, faces, f, i, j)
    d = (i == j ? faces.centre[f] : cells.centre[j]) - cells.centre[i]
    d, _lsq_weight(d ⋅ d)
end

function _lsq_geometry!(G, mesh)
    (; cells, faces) = mesh
    surface_sum!((f, s, i, j) -> ((d, w) = lsq_offset(cells, faces, f, i, j); w*(d*d')), G, mesh)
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

least_squares!(grad::Grad{LeastSquares,F,R,I,M}, phif, phi, config, skip=()) where {F,R<:VectorField,I<:LSQGeometry,M} =
    _least_squares!(grad, FaceJump(phi, phif), skip)

# G⁻¹ Σ w d J_f over a cell's faces but the `skip` face ranges: the gradient whose face differences fit the jumps J
function _least_squares!(grad, J, skip=())
    (; mesh, result) = grad
    (; cells, faces) = mesh
    surface_sum!(result, mesh) do f, s, i, j
        d, w = lsq_offset(cells, faces, f, i, j)
        i == j && _in(f, skip) ? zero(d) : w*(i == j ? jump(J, f, i) : jump(J, f, i, j))*d
    end
    Ginv = grad.correctors.Ginv
    foreach_cell(i -> result[i] = Ginv[i]*result[i], result)
    exchange!(mesh, result)
    nothing
end

@inline _in(fID, ::Tuple{}) = false
@inline _in(fID, ranges::Tuple) = fID ∈ first(ranges) || _in(fID, Base.tail(ranges))

# ∇ψ = (Σ w (ψ_f - ψ_P) dᵀ) G⁻¹, ψ_f the neighbour value or the boundary face value
function least_squares!(grad::Grad{LeastSquares,F,R,I,M}, psif, psi, config, skip=()) where {F,R<:TensorField,I<:LSQGeometry,M}
    (; mesh, result) = grad
    (; cells, faces) = mesh
    surface_sum!(result, mesh) do f, s, i, j
        d, w = lsq_offset(cells, faces, f, i, j)
        i == j && _in(f, skip) ? zero(psi[i]*d') : w*(((i == j ? psif[f] : psi[j]) - psi[i])*d')
    end
    Ginv = grad.correctors.Ginv
    foreach_cell(i -> result[i] = result[i]*Ginv[i], result)
    exchange!(mesh, result)
    nothing
end

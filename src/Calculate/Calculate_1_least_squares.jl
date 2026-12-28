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

@inline _lsq_weight(d2::T) where T = d2 > zero(T) ? inv(d2) : zero(T)

# w d dᵀ of an offset d of weight 1/|d|²
@inline _lsq_square(d) = _lsq_weight(d ⋅ d)*(d*d')

function _lsq_geometry!(G, mesh, open)
    (; cells, faces) = mesh
    boundary(f, s, i, j) = (S = _lsq_square(faces.centre[f] - cells.centre[i]); _in(f, open) ? zero(S) : S)
    pair(side) = to_side(side, _lsq_square(side.face.dPN))
    surface_sum!((f, s, i, j) -> _lsq_square(cells.centre[j] - cells.centre[i]), G, mesh; boundary, pair)
    foreach_cell(i -> G[i] = _lsq_inverse(G[i]), G)
    G
end

# Directions without data (2D meshes) are removed so G stays invertible. Slivers (nearly collinear neighbours) give a
# noisy gradient along the poorly sampled direction: not regularised, as a shift of G would also bias the exactness for
# linear fields.
@inline function _lsq_inverse(G::SMatrix{3,3,TF}) where TF
    tol = TF(100)*eps(TF)*tr(G)
    G += Diagonal(SVector{3,TF}(G[1,1] <= tol, G[2,2] <= tol, G[3,3] <= tol))
    det(G/tr(G)) > eps(TF) ? inv(G) : inv(G + sqrt(eps(TF))*tr(G)*I) # a cell with open faces may keep neighbours on one line only
end

# NEW SECTION: gradients

least_squares!(grad::Grad{LeastSquares}, phif, phi, skip=()) = _least_squares!(grad, FaceJump(phi, phif), skip)

# G⁻¹ Σ w J_f dᵀ over a cell's faces but the `skip` face ranges: the gradient whose face differences fit the jumps J
# (∇ψ[a,b] = ∂ψ_a/∂x_b for a vector ψ)
function _least_squares!(grad, J, skip=())
    (; mesh, result) = grad
    (; cells, faces) = mesh
    Ginv = grad.correctors.Ginv
    read_ghosts!(mesh, J)
    function boundary(f, s, i, j)
        t = _lsq_term(boundary_jump(J, f, i), faces.centre[f] - cells.centre[i], Ginv[i])
        _in(f, skip) ? zero(t) : t
    end
    # J d is the same from either side
    pair(side) = _lsq_solve(Ginv[own_cell(side)], to_side(side, _lsq_term(jump(J, side.face), side.face.dPN, I)))
    surface_sum!(result, mesh; boundary, pair) do f, s, i, j
        _lsq_term(jump(J, (; id=f, P=i, N=j, side=s)), cells.centre[j] - cells.centre[i], Ginv[i])
    end
    exchange!(mesh, result)
    nothing
end

@inline _lsq_term(J, d, Ginv) = along(J, _lsq_weight(d ⋅ d)*(Ginv*d))
@inline _lsq_solve(Ginv, r::AbstractVector) = Ginv*r
@inline _lsq_solve(Ginv, r::AbstractMatrix) = r*Ginv

@inline _in(fID, ::Tuple{}) = false
@inline _in(fID, ranges::Tuple) = fID ∈ first(ranges) || _in(fID, Base.tail(ranges))

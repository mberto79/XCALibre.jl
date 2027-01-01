# NEW SECTION: the plane that fits the differences to the points around

# the gradient whose change over d is J|d|²: J dᵀ, G[a, b] = ∂φ_a/∂x_b
@inline along(J::Number, d) = J*d
@inline along(J::AbstractVector, d) = J*d'

@inline lsq_weight(d2::T) where T = d2 > zero(T) ? inv(d2) : zero(T)

# w d dᵀ of an offset d of weight 1/|d|²
@inline lsq_square(d) = lsq_weight(d ⋅ d)*(d*d')

@inline lsq_term(J, d) = along(J, lsq_weight(d ⋅ d)*d)
@inline lsq_solve(Ginv, r::AbstractVector) = Ginv*r
@inline lsq_solve(Ginv, r::AbstractMatrix) = r*Ginv

# Directions without data (2D meshes) are removed so G stays invertible. Slivers (nearly collinear neighbours) give a
# noisy gradient along the poorly sampled direction: not regularised, as a shift of G would also bias the exactness for
# linear fields.
@inline function lsq_inverse(G::SMatrix{3,3,TF}) where TF
    tol = TF(100)*eps(TF)*tr(G)
    G += Diagonal(SVector{3,TF}(G[1,1] <= tol, G[2,2] <= tol, G[3,3] <= tol))
    det(G/tr(G)) > eps(TF) ? inv(G) : inv(G + sqrt(eps(TF))*tr(G)*I) # a cell with open faces may keep neighbours on one line only
end

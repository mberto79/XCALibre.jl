export MFaceBased

"""
    MFaceBased()

Face-by-face gradient limiter, selected with `Schemes(limiter=MFaceBased())`: for each face of a cell the
gradient is corrected along the face direction just enough to keep the extrapolated value within the cell and
neighbour values.
"""
struct MFaceBased <: GradientLimiter end
MFaceBased(::AbstractMesh) = throw(Removed08("MFaceBased(mesh)", "give `MFaceBased()`: limiters take no mesh"))

# the faces of a cell correct its gradient one after the other
@inline limited(::MFaceBased, G, i, φ, around) = (φP = φ[i]; fold_neighbours((G, d, j) -> _within(G, d, φ[j] - φP), G, i, around))

# the gradient G corrected along d so that its change over d lies between 0 and Δ
@inline function _within(G, d, Δ)
    δ = reconstruct(G, d)
    z = zero(eltype(δ))
    G + along((clamp.(δ, min.(Δ, z), max.(Δ, z)) - δ)*inv(d⋅d), d) # one division: they are slow on a GPU
end

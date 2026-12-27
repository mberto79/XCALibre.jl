export MFaceBased

"""
    MFaceBased()

Face-by-face gradient limiter, selected with `Schemes(limiter=MFaceBased())`: for each face of a cell the
gradient is corrected along the face direction just enough to keep the extrapolated value within the cell and
neighbour values.
"""
struct MFaceBased <: GradientLimiter end
MFaceBased(::AbstractMesh) = throw(Removed08("MFaceBased(mesh)", "give `MFaceBased()`: limiters take no mesh"))

limiter_work(::MFaceBased, φ) = nothing

# the faces of a cell correct its gradient one after the other
function limit!(::MFaceBased, ∇φ, φ, work)
    (; mesh, result) = ∇φ
    neighbour_sum!((d, i, j) -> (d, φ[j] - φ[i]), result, mesh; op=_within, init=identity)
    exchange!(mesh, result) # a ghost's face list is partial
end

# the gradient G corrected along d so that its change over d lies between 0 and Δ
@inline function _within(G, (d, Δ))
    δ = reconstruct(G, d)
    z = zero(eltype(δ))
    G + along((clamp.(δ, min.(Δ, z), max.(Δ, z)) - δ)*inv(d⋅d), d) # one division: they are slow on a GPU
end

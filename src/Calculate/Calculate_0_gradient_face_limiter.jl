# Face-based gradient limiter: the value extrapolated to a face stays within the values on its two sides, a range widened by
# their difference on each side; each cell takes the smallest factor over its faces. A vector is limited by one factor,
# from its values projected on the extrapolated change.

export FaceBased

"""
    FaceBased()

Face-based gradient limiter, selected with `Schemes(limiter=FaceBased())`: the gradient is scaled so the change
extrapolated to each face stays within twice the difference between the two cells of the face, or that difference
the other way.
"""
struct FaceBased <: GradientLimiter end
FaceBased(::AbstractMesh) = throw(Removed08("FaceBased(mesh)", "give `FaceBased()`: limiters take no mesh"))

limiter_work(::FaceBased, φ) = zero(first(parts(φ)))

function limit!(::FaceBased, ∇φ, φ, λ)
    (; mesh, result) = ∇φ
    neighbour_sum!(λ, mesh; op=min, init=one) do d, i, j
        δ = reconstruct(result[i], d)
        _face_factor(δ⋅δ, δ⋅(φ[j] - φ[i]))
    end
    scale_gradient!(result, λ, mesh)
end

# δ and Δ: the extrapolated change and the difference across the face, both times δ
@inline function _face_factor(δδ, δΔ)
    allowed = max(δΔ, zero(δΔ)) + abs(δΔ)
    δδ > allowed ? allowed/δδ : one(δδ)
end

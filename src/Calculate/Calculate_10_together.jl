export GradientTogether

# NEW SECTION: two fields convected as one

"""
    GradientTogether(φ, K, schemes, bcs; region)

The gradients of the unknown `φ` and of a known field `K` that one flux carries, `φ + K`, limited as those of the sum, so that a uniform `φ + K` is a discrete
solution: `∇(φ + K) = lim(∇φ + ∇K)`, `∇φ = ∇(φ + K) - lim ∇K`. `bcs` are those of `φ`. `grad!` makes both.
"""
struct GradientTogether{GH,GK,S}
    φ::GH # raw gradient of φ with its bcs; ∇(φ + K) - lim ∇K after grad!, read by its convection term
    K::GK # gradient of K, limited with the limiter of φ: across connections as φ, cell values on other boundary faces
    sum::S # φ + K, the field the limiter bounds
end
function GradientTogether(φ, K, s, bcs; on...)
    raw = Grad(K; on..., scheme=s.gradient, bcs=())
    ∇K = s.limiter isa NoLimiter ? raw : Grad(K; on..., scheme=s.gradient, s.limiter, bcs=(), raw)
    GradientTogether(Grad(φ; on..., scheme=s.gradient, bcs), ∇K, zero(K))
end
function grad!(g::GradientTogether)
    grad!(g.φ)
    grad!(g.K)
    _limit_together!(g.K.limiter, g)
    made!(g.φ.result)
end
_limit_together!(::NoLimiter, g) = nothing
function _limit_together!(limiter, g)
    ∇φ, ∇K, raw = g.φ.result, g.K.result, g.K.raw.result
    @. g.sum = g.φ.field + g.K.field
    @. ∇φ += raw
    limit!(limiter, g.φ, g.sum)
    @. ∇φ -= ∇K
end

# the face value of K by the scheme of φ: with its weights, and the correction of φ + K less that of φ, so that φ ≫ K cancels no digits of K
struct TogetherScheme{S,H,GH,T,GT,GK}
    scheme::S
    φ::H
    ∇φ::GH
    sum::T
    ∇sum::GT
    ∇K::GK
end
Adapt.@adapt_structure TogetherScheme
TogetherScheme(scheme, g::GradientTogether) = TogetherScheme(scheme, g.φ.field, g.φ.result, @field(g.φ.field + g.K.field), @field(g.φ.result + g.K.result), g.K.result)
Discretise.requires(::TogetherScheme) = ()
foot_of(s::TogetherScheme, flux, grad) = s.∇K
@inline function Discretise.face_value((; scheme, φ, ∇φ, sum, ∇sum)::TogetherScheme, face, flux, K)
    (; P, N), (wP, wN) = face, face_weights(scheme, face, flux)
    wP*K.φ_owner + wN*K.φ_neighbour + face_correction(scheme, face, flux, CellPair(sum, ∇sum, P, N)) -
        face_correction(scheme, face, flux, CellPair(φ, ∇φ, P, N))
end

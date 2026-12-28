export WALE

"""
    WALE(; C=0.325)

Wall-adapting local eddy-viscosity LES model (Nicoud and Ducros, 1999). Owns `nut` and `nutf` (derived).
"""
@kwdef struct WALE{T} <: AbstractLESModel
    C::T = 0.325
end

fields(::WALE) = (nut = FieldSpec(ScalarField; units=SI.kinematic_viscosity, solved=false), nutf = FieldSpec(FaceScalarField; units=SI.kinematic_viscosity, solved=false))

dependencies(::Type{<:WALE}) = (:U,)

function setup(model::WALE, state)
    (; U, nut, nutf, region) = state
    Δ = _filter_width2(region, model.C)
    (; Δ, ∇U=bind!(region, grad(U)), nutface=bind!(region, face(nut; buffer=nutf)))
end

update!(model::Bound{<:WALE}) = derived!(model)

function derived!(model::Bound{<:WALE})
    (; nut, Δ, ∇U) = model
    refresh!(∇U)
    @. nut = Δ*wale_rate(∇U) # Δ is (CΔ)²
    face_viscosity!(model.nutface)
end

# (Sᵈ:Sᵈ)^(3/2)/((S:S)^(5/2) + (Sᵈ:Sᵈ)^(5/4)), Sᵈ the traceless symmetric part of ∇U²; zero where ∇U is
@inline function wale_rate(G)
    TF = eltype(G)
    S, Sd = symm(G), dev(symm(G*G))
    SS, SdSd = S⋅S, Sd⋅Sd
    num, den = SdSd^TF(1.5), SS^TF(2.5) + SdSd^TF(1.25)
    ifelse(den > 0, num/den, zero(num))
end

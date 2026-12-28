export WALE

"""
    WALE(; C=0.325)

Wall-adapting local eddy-viscosity LES model (Nicoud and Ducros, 1999). Owns `nut` and `nutf` (derived).
"""
@kwdef struct WALE{T} <: AbstractLESModel
    C::T = 0.325
end

fields(::WALE) = (nut = FieldSpec(ScalarField; units=SI.kinematic_viscosity, solved=false), nutf = face_values(FaceScalarField, :nut; units=SI.kinematic_viscosity))

@maths derived!((; nut, U, C, filter_width)::WALE) = nut .= (C*filter_width)^2*wale_rate.(grad(U))

# (Sᵈ:Sᵈ)^(3/2)/((S:S)^(5/2) + (Sᵈ:Sᵈ)^(5/4)), Sᵈ the traceless symmetric part of ∇U²; zero where ∇U is
@inline function wale_rate(G)
    TF = eltype(G)
    S, Sd = symm(G), dev(symm(G*G))
    SS, SdSd = S⋅S, Sd⋅Sd
    num, den = SdSd^TF(1.5), SS^TF(2.5) + SdSd^TF(1.25)
    ifelse(den > 0, num/den, zero(num))
end

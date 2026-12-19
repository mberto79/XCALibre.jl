export WALE

"""
    WALE(; C=0.325)

Wall-adapting local eddy-viscosity LES model (Nicoud and Ducros, 1999). Owns `nut` and `nutf` (derived).
Until 0.8.0 a case gives it as `LES{WALE}(C=0.325)`.
"""
@kwdef struct WALE{T} <: AbstractLESModel
    C::T = 0.325
end

LES{WALE}(; C=0.325) = LES{WALE}(WALE(C))

fields(::WALE) = (nut = FieldSpec(ScalarField; units=SI.kinematic_viscosity, solved=false), nutf = FieldSpec(FaceScalarField; units=SI.kinematic_viscosity, solved=false))

dependencies(::Type{<:WALE}) = (:U,)

function setup(model::WALE, state)
    (; U, nut, nutf, region) = state
    Δ = ScalarField(mesh(region))
    on_geometry!(region, () -> (delta!(Δ, mesh(region), region.numerics); @. Δ.values = (Δ.values*model.C)^2))
    (; Δ, ∇U=bind!(region, grad(U)), nutface=bind!(region, face(nut; bcs=nut, buffer=nutf)))
end

update!(model::Bound{<:WALE}) = derived!(model)

function derived!(model::Bound{<:WALE})
    (; nut, nutf, Δ, ∇U, region) = model
    ∇Ur = ∇U.result
    foreach_cell(nut) do i
        G = ∇Ur[i]
        Tf = eltype(G)
        S = symm(G)
        SS = S⋅S
        Sd = dev(symm(G*G)) # traceless symmetric part of the squared velocity gradient
        SdSd = Sd⋅Sd
        num = SdSd^Tf(1.5)
        den = SS^Tf(2.5) + SdSd^Tf(1.25)
        nut[i] = ifelse(den > 0, Δ[i]*num/den, zero(num)) # Δ is (CΔ)²; den = 0 where ∇U = 0
    end
    interpolate!(model.nutface)
end

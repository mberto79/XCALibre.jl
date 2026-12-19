export Smagorinsky

"""
    Smagorinsky(; C=0.15)

Smagorinsky LES model: `nut = (CΔ)²|S|√2`. Owns `nut` and `nutf` (derived). Until 0.8.0 a case gives it as
`LES{Smagorinsky}(C=0.15)`.
"""
@kwdef struct Smagorinsky{T} <: AbstractLESModel
    C::T = 0.15
end

LES{Smagorinsky}(; C=0.15) = LES{Smagorinsky}(Smagorinsky(C))

fields(::Smagorinsky) = (nut = FieldSpec(ScalarField; units=SI.kinematic_viscosity, solved=false), nutf = FieldSpec(FaceScalarField; units=SI.kinematic_viscosity, solved=false))

dependencies(::Type{<:Smagorinsky}) = (:U,)

function setup(model::Smagorinsky, state)
    (; U, nut, nutf, region) = state
    Δ = _filter_width2(region, model.C)
    (; Δ, ∇U=bind!(region, grad(U)), nutface=bind!(region, face(nut; bcs=nut, buffer=nutf)))
end

update!(model::Bound{<:Smagorinsky}) = derived!(model)

function derived!(model::Bound{<:Smagorinsky})
    (; nut, nutf, Δ, ∇U, region) = model
    ∇Ur = ∇U.result
    foreach_cell(nut) do i
        nut[i] = Δ[i]*sqrt(_S2(∇Ur[i])) # Δ is (CΔ)²
    end
    interpolate!(model.nutface)
end

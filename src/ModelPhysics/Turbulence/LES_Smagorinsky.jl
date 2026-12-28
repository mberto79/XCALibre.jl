export Smagorinsky

"""
    Smagorinsky(; C=0.15)

Smagorinsky LES model: `nut = (CΔ)²|S|√2`. Owns `nut` and `nutf` (derived).
"""
@kwdef struct Smagorinsky{T} <: AbstractLESModel
    C::T = 0.15
end

fields(::Smagorinsky) = (nut = FieldSpec(ScalarField; units=SI.kinematic_viscosity, solved=false), nutf = FieldSpec(FaceScalarField; units=SI.kinematic_viscosity, solved=false))

dependencies(::Type{<:Smagorinsky}) = (:U,)

function setup(model::Smagorinsky, state)
    (; U, nut, nutf, region) = state
    Δ = _filter_width2(region, model.C)
    (; Δ, ∇U=bind!(region, grad(U)), nutface=bind!(region, face(nut; buffer=nutf)))
end

update!(model::Bound{<:Smagorinsky}) = derived!(model)

function derived!(model::Bound{<:Smagorinsky})
    (; nut, Δ, ∇U) = model
    refresh!(∇U)
    @. nut = Δ*sqrt(_S2(∇U)) # Δ is (CΔ)²
    face_viscosity!(model.nutface)
end

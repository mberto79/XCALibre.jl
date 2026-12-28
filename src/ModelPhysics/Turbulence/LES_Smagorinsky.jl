export Smagorinsky

"""
    Smagorinsky(; C=0.15)

Smagorinsky LES model: `nut = (CΔ)²|S|√2`. Owns `nut` and `nutf` (derived).
"""
@kwdef struct Smagorinsky{T} <: AbstractLESModel
    C::T = 0.15
end

fields(::Smagorinsky) = (nut = FieldSpec(ScalarField; units=SI.kinematic_viscosity, solved=false), nutf = face_values(FaceScalarField, :nut; units=SI.kinematic_viscosity))

@maths derived!((; nut, U, C, filter_width)::Smagorinsky) = nut .= (C*filter_width)^2*sqrt(2*magsqr(symm(grad(U))))

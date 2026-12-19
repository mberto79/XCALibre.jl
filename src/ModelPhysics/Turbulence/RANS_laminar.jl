export Laminar

"""
    Laminar()

No turbulence model: the effective viscosity is the laminar one. Owns `nut` and `nutf`, constant zeros.
"""
struct Laminar <: AbstractDummyTurbulenceModel end

fields(::Laminar) = (nut=FieldSpec(ConstantScalar; units=SI.kinematic_viscosity, solved=false), nutf=FieldSpec(ConstantScalar; units=SI.kinematic_viscosity, solved=false, output=false))

update!(::Bound{<:Laminar}) = nothing

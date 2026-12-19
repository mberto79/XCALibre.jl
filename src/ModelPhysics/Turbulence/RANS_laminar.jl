export Laminar

"""
    Laminar()

No turbulence model: the effective viscosity is the laminar one. Owns `nut` and `nutf`, constant zeros.
Until 0.8.0 a case gives it as `RANS{Laminar}()` or `LES{Laminar}()`.
"""
struct Laminar <: AbstractDummyTurbulenceModel end

RANS{Laminar}() = RANS{Laminar}(Laminar())
LES{Laminar}() = LES{Laminar}(Laminar())

fields(::Laminar) = (nut=FieldSpec(ConstantScalar; units=SI.kinematic_viscosity, solved=false), nutf=FieldSpec(ConstantScalar; units=SI.kinematic_viscosity, solved=false, output=false))

update!(::Bound{<:Laminar}) = nothing

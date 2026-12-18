export Laminar

"""
    Laminar()

No turbulence model: the effective viscosity is the laminar one. Owns `nut`, a constant zero.
Until 0.8.0 a case gives it as `RANS{Laminar}()` or `LES{Laminar}()`.
"""
struct Laminar <: AbstractDummyTurbulenceModel end

RANS{Laminar}() = RANS{Laminar}(Laminar())
LES{Laminar}() = LES{Laminar}(Laminar())

fields(::Laminar) = (nut = FieldSpec(ConstantScalar; solved=false),)

update!(::Bound{<:Laminar}) = nothing

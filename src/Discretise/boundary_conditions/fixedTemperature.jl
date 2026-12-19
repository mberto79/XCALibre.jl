export FixedTemperature

"""
    FixedTemperature(patch::Symbol, T)

The temperature `T` on `patch`. On the energy variable (`he`) the face value is the energy of `T`, with `cp`
and `gamma` of the material in the wall cell and `Tref` of the energy model; on `T` it is `T`.

# Example
    FixedTemperature(:inlet, 300.0)
"""
struct FixedTemperature{P,V,E} <: AbstractDirichlet
    patch::P
    value::V
    energy::E # the energy model, set when the BC binds to its energy variable
end
FixedTemperature(patch, T) = FixedTemperature(patch, T, nothing)
units(::Type{<:FixedTemperature}) = (value=SI.temperature,)

const OnTemperature = FixedTemperature{<:Any,<:Any,Nothing}
dependencies(::Type{<:OnTemperature}) = ()
dependencies(::Type{<:FixedTemperature}) = (cp=:cp, gamma=:gamma)

@inline boundary_law(bc::OnTemperature, face, data, step) = Value(bc.value)
@inline boundary_law(bc::FixedTemperature, face, data, step) =
    Value(bc.energy(bc.value, data.cp[face.cell], data.gamma[face.cell]))

export FixedTemperature

"""
    FixedTemperature(patch::Symbol, T)

The temperature `T` on `patch`. On the energy variable (`he`) the face value is the energy of `T`, from the caloric
law of the material and `Tref` of the energy model; on `T` it is `T`.

# Example
    FixedTemperature(:inlet, 300.0)
"""
struct FixedTemperature{P,V,E} <: AbstractDirichlet
    patch::P
    value::V
    energy::E # the energy of a temperature (EnergyOf), set when the BC binds to the energy variable
end
FixedTemperature(patch, T) = FixedTemperature(patch, T, nothing)
units(::Type{<:FixedTemperature}) = (value=SI.temperature,)

const OnTemperature = FixedTemperature{<:Any,<:Any,Nothing}

@inline boundary_law(bc::OnTemperature, face, data, step) = Value(bc.value)
@inline boundary_law(bc::FixedTemperature, face, data, step) = Value(bc.energy(bc.value))

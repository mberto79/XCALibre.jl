export FixedTemperature
export Enthalpy
export IEnergy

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

# the 0.7 converters, read from the material and the energy model instead; removed with the migration
@kwdef struct Enthalpy{C,F}
    cp::C
    Tref::F
end
@kwdef struct IEnergy{C,F}
    cv::C
    Tref::F
end
FixedTemperature(patch, ::Union{Enthalpy,IEnergy}; T) = FixedTemperature(patch, T)

const OnTemperature = FixedTemperature{<:Any,<:Any,Nothing}
dependencies(::Type{<:OnTemperature}) = ()
dependencies(::Type{<:FixedTemperature}) = (cp=:cp, gamma=:gamma)

@inline boundary_law(bc::OnTemperature, face, data, step) = Value(bc.value)
@inline boundary_law(bc::FixedTemperature, face, data, step) =
    Value(bc.energy(bc.value, data.cp[face.cell], data.gamma[face.cell]))

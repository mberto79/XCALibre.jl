export AbstractEnergyModel
export Isothermal

abstract type AbstractEnergyModel <: AbstractModel end

"""
    Isothermal()

No energy equation: the temperature is uniform and plays no part.
"""
struct Isothermal <: AbstractEnergyModel end

_declare(::Isothermal, mesh) = nothing

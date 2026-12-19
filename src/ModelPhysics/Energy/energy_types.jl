export AbstractEnergyModel, Energy
export Isothermal

abstract type AbstractEnergyModel <: AbstractModel end

# today's wrapper: `Energy{SensibleEnthalpy}(Tref=...)` holds the parameter struct until 0.8.0
struct Energy{T,ARG}
    args::ARG
end

"""
    Isothermal()

No energy equation: the temperature is uniform and plays no part.
"""
struct Isothermal <: AbstractEnergyModel end

Energy{Isothermal}() = Energy{Isothermal,Isothermal}(Isothermal())
_declare(::Isothermal, mesh) = nothing

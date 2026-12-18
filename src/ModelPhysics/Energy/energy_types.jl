export AbstractEnergyModel, Energy
export Isothermal

abstract type AbstractEnergyModel <: AbstractModel end

# today's wrapper: `Energy{SensibleEnthalpy}(Tref=...)` holds the parameter struct until 0.8.0
struct Energy{T,ARG}
    args::ARG
end
(energy::Energy)(mesh, part) = Declared(_energy(energy.args, part), mesh)
_energy(m, part) = m

"""
    Isothermal()

No energy equation: the temperature is uniform and plays no part.
"""
struct Isothermal <: AbstractEnergyModel end

Energy{Isothermal}() = Energy{Isothermal,Nothing}(nothing)
(energy::Energy{Isothermal})(mesh, part) = nothing

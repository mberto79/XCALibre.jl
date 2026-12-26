# module Energy

using Atomix
using KernelAbstractions
using Accessors
using StaticArrays
using LinearAlgebra
using Adapt
using XCALibre.Mesh
using XCALibre.Fields
using XCALibre.ModelFramework
using XCALibre.Discretise
using XCALibre.ModelPhysics
using XCALibre.Solve
using XCALibre.Calculate
using XCALibre.IOFormats

include("energy_types.jl")

# the field a FixedTemperature gives the energy of; `nothing` for a model without one
energy_variable(model) = nothing

# Energy models
include("fixed_temperature.jl")
include("viscous_work.jl")
include("he_energy.jl")
include("mixture_enthalpy.jl")
include("Conduction.jl")
include("conjugate_heat.jl")
include("surface_radiation.jl")
include("heat_flux.jl")



# end # end module
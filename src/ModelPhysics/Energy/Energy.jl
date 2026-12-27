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

# the field an energy model solves in place of the temperature, `:T` for one that solves T itself
energy_variable(model) = :T

# Energy models
include("temperature_conditions.jl")
include("viscous_work.jl")
include("he_energy.jl")
include("temperature.jl")
include("mixture_enthalpy.jl")
include("Conduction.jl")
include("conjugate_heat.jl")
include("surface_radiation.jl")
include("heat_flux.jl")



# end # end module
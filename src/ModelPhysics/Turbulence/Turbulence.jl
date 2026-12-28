# module Turbulence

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

include("turbulence_types.jl")
include("production.jl")
include("wall_functions.jl")
include("eddy_diffusivity.jl")

# RANS models
include("RANS_laminar.jl")
include("film_closures.jl")
include("RANS_kOmega.jl")
include("RANS_kOmegaSST.jl")
include("RANS_kOmegaLKE.jl")

# LES models
include("LES_functions.jl")
include("LES_Smagorinsky.jl")
include("LES_KEquation.jl")
include("LES_WALE.jl")


# end # end module

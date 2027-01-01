module Mesh

using StaticArrays
using LinearAlgebra
using Setfield
using Adapt
using KernelAbstractions
using GPUArrays
using XCALibre.Multithread: _active_backend, foreach_cell, KernelView
import XCALibre.Multithread: nonvalue, value_type
# using CUDA, AMDGPU

include("Mesh_0_types.jl")

include("Mesh_1_functions.jl")

include("Mesh_2_reorder.jl")

include("Mesh_3_check.jl")
include("Mesh_4_geometry.jl")
include("Mesh_5_cellgroups.jl")
include("Mesh_6_connections.jl")
include("Mesh_7_facegroups.jl")
include("Mesh_8_view_factors.jl")
include("Mesh_9_surface.jl")

end
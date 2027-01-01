module BlockMesher2D

using StaticArrays
using LinearAlgebra
using Accessors
using Adapt
using KernelAbstractions

import XCALibre.Mesh as XMesh
using XCALibre.UNV2: update_mesh_format

include("0_mesh_types.jl")
include("1_builder_types.jl")
include("2_builder.jl")
include("3_connectivity.jl")
include("6_generate.jl")

end
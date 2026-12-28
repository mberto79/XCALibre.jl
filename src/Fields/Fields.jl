module Fields

using Adapt
using KernelAbstractions
# using CUDA
using LinearAlgebra
using SparseArrays
using StaticArrays
import KernelAbstractions as KA

using XCALibre.Multithread
import XCALibre.Multithread: kernel_backend, kernel_index_array, value_type
using XCALibre.Multithread: plain
using XCALibre.Multithread: _args_backend
using XCALibre.Mesh
using XCALibre.Mesh: rotate, Across

include("Fields_0_types.jl")
include("Fields_1_kernel_view.jl")
include("Fields_2_broadcast.jl")
include("Fields_2_formula.jl")
include("Fields_3_features.jl")
include("Fields_4_writes.jl")

end
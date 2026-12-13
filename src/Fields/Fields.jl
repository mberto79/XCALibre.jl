module Fields

using Adapt
using KernelAbstractions
# using CUDA
using LinearAlgebra
using SparseArrays
using StaticArrays
import KernelAbstractions as KA

using XCALibre.Multithread
using XCALibre.Multithread: _sized
import XCALibre.Multithread: kernel_backend, kernel_index_array
using XCALibre.Mesh

include("Fields_0_types.jl")
include("Fields_1_kernel_view.jl")
include("Fields_2_broadcast.jl")

end
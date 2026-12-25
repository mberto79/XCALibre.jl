module Multithread

export AutoTune
export value_type

using KernelAbstractions
import AcceleratedKernels as AK
using SparseArrays
using SparseMatricesCSR
using LinearAlgebra
import Krylov

import Base
import LinearAlgebra
import SparseArrays
import KernelAbstractions
import Adapt
using StaticArrays: StaticArray, SVector
using ScopedValues: ScopedValue, with

include("spmvm.jl")
include("xvector.jl")
include("firsttouch.jl")

struct AutoTune end

"""
    value_type(x)

Number type of the values held by `x`: the float type of a mesh, the element type of a
field's or an array's storage. Coefficients and boundary values are converted to it.
"""
function value_type end
value_type(a::AbstractArray) = eltype(a)

# the number itself, without the derivatives it may carry (ForwardDiff extension): for time steps and stop tests
plain(x::Real) = x

include("Multithread_1_launch.jl")

end # end module
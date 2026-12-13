module Multithread

export AutoTune
export _setup, _dynamic_setup, xcal_foreach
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

_setup(backend::CPU, workgroup::AutoTune, ndrange::I) where {I<: Integer} = begin
    (backend, cld(max(ndrange, one(I)), Threads.nthreads()), ndrange)
end

_setup(backend, workgroup::I, ndrange::I) where {I<: Integer} = begin
    (backend, workgroup, ndrange)
end

# Counterpart to _setup for kernels whose size changes between launches. Sizes given to a
# kernel constructor become type parameters, recompiling the kernel for every distinct
# size, so these are returned as launch keywords and the kernel is built from the backend.
_dynamic_setup(backend, workgroup, ndrange) = begin
    _, wg, nd = _setup(backend, workgroup, ndrange)
    (workgroupsize=wg, ndrange=nd)
end

# A kernel built with its launch range becomes a new type per range, so every mesh, patch and rank
# size compiles its own copy; _sized fixes only a configured workgroup and passes the range at launch.
struct SizedLaunch{K,N}
    kernel::K
    ndrange::N
end
(s::SizedLaunch)(args...; ndrange=s.ndrange) = s.kernel(args...; ndrange)

struct AutoSizedLaunch{K,W,N}
    kernel::K
    workgroupsize::W
    ndrange::N
end
(s::AutoSizedLaunch)(args...; ndrange=s.ndrange) = s.kernel(args...; workgroupsize=s.workgroupsize, ndrange)

_sized(f, backend, workgroup::Integer, ndrange) = SizedLaunch(f(backend, workgroup), ndrange)
_sized(f, backend, workgroup, ndrange) = begin
    _, wg, nd = _setup(backend, workgroup, ndrange)
    AutoSizedLaunch(f(backend), wg, nd)
end

xcal_foreach(func, arr, config) = begin
    (; backend, workgroup) = config.hardware
    _xcal_foreach(func, arr, backend, workgroup)
end

_xcal_foreach(func, arr, backend::CPU, workgroup) = begin
    backend.static && return _static_foreach(func, length(arr))
    _, workgroup, _ = _setup(backend, workgroup, length(arr))
    AK.foreachindex(func, arr, min_elems=workgroup, block_size=workgroup)
end

# CPU(static=true): the solver's fixed chunks (chunk c on thread c, as xmul! and first touch), so each
# thread keeps the cells whose pages sit in its NUMA domain; AcceleratedKernels schedules tasks
# dynamically and splits most ranges into nthreads - 1 tasks, leaving one thread idle
@inline function _static_foreach(func::F, n) where F
    _foreach_chunk(n) do r
        for i ∈ r
            @inline func(i)
        end
    end
end

# AcceleratedKernels passes the closure to a callee that is not inlined, so its captured
# environment is copied to per-thread local memory. A kernel that calls it directly is
# scalarised instead, which matters because closures here capture whole fields.
_xcal_foreach(func, arr, backend, workgroup) = begin
    kernel! = _xcal_foreach!(backend)
    kernel!(func; _dynamic_setup(backend, workgroup, length(arr))...)
end

@kernel inbounds=true function _xcal_foreach!(func)
    i = @index(Global)
    @inline func(i)
end

include("Multithread_1_launch.jl")

end # end module
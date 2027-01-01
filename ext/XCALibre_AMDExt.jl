module XCALibre_AMDExt

if isdefined(Base, :get_extension)
    using AMDGPU
else
    using ..AMDGPU
end

using XCALibre, Adapt, SparseArrays

const SPARSEGPU = AMDGPU.rocSPARSE.ROCSparseMatrixCSR
const BACKEND = ROCBackend
using AMDGPU.rocSPARSE: ic0!, ilu0!

# NEW SECTION: distributed meshes (mirrors XCALibre_CUDAExt; NOT lab-verified, no AMD hardware)

import XCALibre.Distribute
import XCALibre.Distribute: DistributedMesh

# kernels get the wrapped device mesh: host partition/procs metadata is not isbits and
# no kernel reads it (HaloExchange/PETSc hold their own device copies)
Adapt.adapt_structure(to::AMDGPU.Runtime.Adaptor, dm::DistributedMesh) =
    Adapt.adapt(to, getfield(dm, :mesh))

Distribute.bind_device!(::BACKEND, rank::Integer) =
    (AMDGPU.device_id!(rank % length(AMDGPU.devices()) + 1); nothing) # device_id! is 1-based
Distribute.ndevices(::BACKEND) = length(AMDGPU.devices())

# PETSc.jl has no HIP memory backend, so a device Vec cannot be handed back as a ROCArray
Distribute.petsc_device_info(::ROCArray) = error("PETScSolver: distributed solves on AMD GPUs " *
    "are not supported, because PETSc.jl cannot expose PETSc's HIP vectors as device arrays. " *
    "Run on the CPU backend or on a CUDA GPU with a CUDA-enabled PETSc.")

import XCALibre.ModelFramework: _nzval, _rowptr, _colval, get_sparse_fields, 
                                _build_A, _build_opA, with_values

_build_A(backend::BACKEND, i, j, v, n) = begin
    A = sparse(i, j, v, n, n)
    SPARSEGPU(A)
end

_build_opA(A::SPARSEGPU) = A # opA field is never read; skip the unused KrylovOperator
with_values(A::SPARSEGPU, nzval) = SPARSEGPU(A.rowPtr, A.colVal, nzval, A.dims)
@inline _nzval(A::SPARSEGPU) = A.nzVal
@inline _rowptr(A::SPARSEGPU) = A.rowPtr
@inline _colval(A::SPARSEGPU) = A.colVal
@inline get_sparse_fields(A::SPARSEGPU) = begin
    A.nzVal, A.colVal, A.rowPtr
end

import XCALibre.Solve: _m, _n, factorise!

_m(A::SPARSEGPU) = A.dims[1]
_n(A::SPARSEGPU) = A.dims[2]

# the last argument: one-based indices
factorise!(::Type{IC0GPU}, A::SPARSEGPU) = ic0!(A, 'O')
factorise!(::Type{ILU0GPU}, A::SPARSEGPU) = ilu0!(A, 'O')

end # end module


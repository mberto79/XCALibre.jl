module XCALibre_AMDExt

if isdefined(Base, :get_extension)
    using AMDGPU
else
    using ..AMDGPU
end

using XCALibre, Adapt, SparseArrays, SparseMatricesCSR, KernelAbstractions
using LinearAlgebra, LinearOperators
import KrylovPreconditioners as KP

const SPARSEGPU = AMDGPU.rocSPARSE.ROCSparseMatrixCSR
const BACKEND = ROCBackend
const GPUARRAY = ROCArray
using AMDGPU.rocSPARSE: ic0!, ic0, ilu0!, ilu0

function XCALibre.Mesh._convert_array!(arr, backend::BACKEND)
    return adapt(GPUARRAY, arr) # using GPUARRAY
end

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
@inline XCALibre.Solve._nzval(A::SPARSEGPU) = A.nzVal
@inline XCALibre.Solve._rowptr(A::SPARSEGPU) = A.rowPtr
@inline XCALibre.Solve._colval(A::SPARSEGPU) = A.colVal
@inline get_sparse_fields(A::SPARSEGPU) = begin
    A.nzVal, A.colVal, A.rowPtr
end

import XCALibre.Solve: Preconditioner, DILUprecon, _m, _n, update_preconditioner!

function sparse_array_deconstructor_preconditioners(arr::SPARSEGPU)
    (; colVal, rowPtr, nzVal, dims) = arr
    return colVal, rowPtr, nzVal, dims[1], dims[2]
end

_m(A::SPARSEGPU) = A.dims[1]
_n(A::SPARSEGPU) = A.dims[2]

# DILU Preconditioner (hybrid implementation for now)

Preconditioner{DILU}(Agpu::SPARSEGPU{F,I}) where {F,I} = begin
    i, j, v = findnz(Agpu)
    ih = adapt(CPU(), i)
    jh = adapt(CPU(), j)
    vh = adapt(CPU(), v)
    n = max(maximum(ih), maximum(jh))
    A = sparsecsr(ih, jh, vh, n , n)
    m, n = size(A)
    m == n || throw("Matrix not square")
    D = zeros(F, m)
    Di = zeros(I, m)
    XCALibre.Solve.diagonal_indices!(Di, A)
    S = DILUprecon(A, D, Di)
    P = S
    Preconditioner{DILU,typeof(Agpu),typeof(P),typeof(S)}(Agpu,P,S)
end

update_preconditioner!(P::Preconditioner{DILU,M,PT,S},  mesh) where {M<:SPARSEGPU,PT,S} =
begin
    KernelAbstractions.copyto!(CPU(), P.storage.A.nzval, P.A.nzVal)
    XCALibre.Solve.update_dilu_diagonal!(P, mesh)
    nothing
end

# IC0GPU

struct GPUPredonditionerStorage{A,B,C}
    P::A
    L::B 
    U::C
end

Preconditioner{IC0GPU}(A::SPARSEGPU) = begin
    m, n = size(A)
    m == n || throw("Matrix not square")
    PS = ic(A, 'O')
    L = KP.TriangularOperator(PS, 'L', 'N', nrhs=1, transa='N')
    U = KP.TriangularOperator(PS, 'L', 'N', nrhs=1, transa='T')
    S = GPUPredonditionerStorage(PS,L,U)

    T = eltype(A.nzVal)
    z = KernelAbstractions.zeros(BACKEND(), T, n)

    P = LinearOperator(T, n, n, true, true, (y, x) -> ldiv_ic0!(S, x, y, z))

    Preconditioner{IC0GPU,typeof(A),typeof(P),typeof(S)}(A,P,S)
end

function ldiv_ic0!(S, x, y, z)
    ldiv!(z, S.L, x)   # Forward substitution with L
    ldiv!(y, S.U, z)  # Backward substitution with Lᴴ
    return y
end

update_preconditioner!(P::Preconditioner{IC0GPU,M,PT,S},  mesh) where {M<:SPARSEGPU,PT,S} = 
begin
    P.storage.P.nzVal .= P.A.nzVal
    ic!(P.storage.P, 'O')
    KP.update!(P.storage.L, P.storage.P)
    KP.update!(P.storage.U, P.storage.P)
    nothing
end

# ILU0GPU

Preconditioner{ILU0GPU}(A::SPARSEGPU) = begin
    m, n = size(A)
    m == n || throw("Matrix not square")
    PS = ilu(A, 'O')
    L = KP.TriangularOperator(PS, 'L', 'U', nrhs=1, transa='N')
    U = KP.TriangularOperator(PS, 'U', 'N', nrhs=1, transa='N')
    S = GPUPredonditionerStorage(PS,L,U)

    T = eltype(A.nzVal)
    z = KernelAbstractions.zeros(BACKEND(), T, n)

    P = LinearOperator(T, n, n, true, true, (y, x) -> ldiv_ilu0!(S, x, y, z))

    Preconditioner{ILU0GPU,typeof(A),typeof(P),typeof(S)}(A,P,S)
end

function ldiv_ilu0!(S, x, y, z)
    ldiv!(z, S.L, x)   # Forward substitution with L
    ldiv!(y, S.U, z)  # Backward substitution with Lᴴ
    return y
end

update_preconditioner!(P::Preconditioner{ILU0GPU,M,PT,S},  mesh) where {M<:SPARSEGPU,PT,S} = 
begin
    P.storage.P.nzVal .= P.A.nzVal
    ilu!(P.storage.P, 'O')
    KP.update!(P.storage.L, P.storage.P)
    KP.update!(P.storage.U, P.storage.P)
    nothing
end

import LinearAlgebra.ldiv!, LinearAlgebra.\
export ldiv!

ldiv!(x::GPUARRAY, P::DILUprecon{M,V,VI}, b) where {M<:AbstractSparseArray,V,VI} =
begin
    xcpu = Vector(x)
    bcpu = Vector(b)
    XCALibre.Solve.forward_substitution!(xcpu, P, bcpu)
    XCALibre.Solve.backward_substitution!(xcpu, P, xcpu)
    KernelAbstractions.copyto!(BACKEND(), x, xcpu)
end

end # end module


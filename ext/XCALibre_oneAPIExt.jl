module XCALibre_oneAPIExt

if isdefined(Base, :get_extension)
    using oneAPI
else
    using ..oneAPI
end

using XCALibre, SparseArrays

const SPARSEGPU = oneAPI.oneMKL.oneSparseMatrixCSR
const BACKEND = oneAPIBackend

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

import XCALibre.Solve: _m, _n

_m(A::SPARSEGPU) = A.dims[1]
_n(A::SPARSEGPU) = A.dims[2]

end # end module


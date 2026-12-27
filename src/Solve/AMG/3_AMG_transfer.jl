@kernel function _amg_csr_matvec!(y, rowptr, colval, nzval, x)
    i = @index(Global)
    acc = zero(eltype(y))
    @inbounds for p in rowptr[i]:(rowptr[i + 1] - 1)
        acc += nzval[p] * x[colval[p]]
    end
    y[i] = acc
end

@kernel function _amg_csr_residual!(r, rowptr, colval, nzval, x, b)
    i = @index(Global)
    acc = zero(eltype(r))
    @inbounds for p in rowptr[i]:(rowptr[i + 1] - 1)
        acc += nzval[p] * x[colval[p]]
    end
    @inbounds r[i] = b[i] - acc
end

@kernel function _amg_csr_matvec_add!(x, rowptr, colval, nzval, coarse_x)
    i = @index(Global)
    acc = zero(eltype(x))
    @inbounds for p in rowptr[i]:(rowptr[i + 1] - 1)
        acc += nzval[p] * coarse_x[colval[p]]
    end
    @inbounds x[i] += acc
end

@kernel function _amg_add!(x, y)
    i = @index(Global)
    @inbounds x[i] += y[i]
end

function _add_amg!(hierarchy::AbstractAMGHierarchy, x, y)
    launch!(_amg_add!, length(x), x, y)
    return x
end

function _matvec!(hierarchy::AMGHierarchy, y, A::AMGMatrixCSR, x)
    launch!(_amg_csr_matvec!, _m(A), y, _rowptr(A), _colval(A), _nzval(A), x)
    return y
end

function _matvec!(hierarchy::AbstractAMGHierarchy, y, A::Union{SparseXCSR,SparseMatricesCSR.SparseMatrixCSR}, x)
    launch!(_amg_csr_matvec!, _m(A), y, _rowptr(A), _colval(A), _nzval(A), x)
    return y
end

function _residual!(hierarchy::AbstractAMGHierarchy, r, A::Union{SparseXCSR,SparseMatricesCSR.SparseMatrixCSR}, x, b)
    launch!(_amg_csr_residual!, _m(A), r, _rowptr(A), _colval(A), _nzval(A), x, b)
    return r
end

# r = b - A x₀; `start` holds it when the caller has taken it
_start_residual!(hierarchy, r, A, x, b, ::Nothing) = _residual!(hierarchy, r, A, x, b)
_start_residual!(hierarchy, r, A, x, b, start) = _copy_amg!(hierarchy, r, start)

function _restrict!(hierarchy::AMGHierarchy, coarse_rhs, R, residual)
    _matvec!(hierarchy, coarse_rhs, R, residual)
    return coarse_rhs
end

function _prolongate_add!(hierarchy::AMGHierarchy, x, P, coarse_x, tmp)
    launch!(_amg_csr_matvec_add!, _m(P), x, _rowptr(P), _colval(P), _nzval(P), coarse_x)
    return x
end

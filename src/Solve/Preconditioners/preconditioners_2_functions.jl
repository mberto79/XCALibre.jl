export set_preconditioner
export update_preconditioner!

set_preconditioner(PT::T, eqn) where T<:PreconditionerType = begin
    Preconditioner{T}(eqn.equation.A, eqn.equation.diag_nz)
end

set_preconditioner(PT::T, eqn, BCs, config
) where T<:PreconditionerType = 
begin
    phi = get_phi(eqn)
    mesh = phi.mesh
    TF = _get_float(mesh)
    time = zero(TF) # assumes simulation starts at time = 0 (might need generalising)

    if typeof(phi) <: AbstractVectorField

        discretise!(
            eqn, get_phi(eqn), config) # should this be float?

        time = zero(TF)
        apply_boundary_conditions!(eqn, BCs, XDir(1), time, config)

    elseif typeof(phi) <: AbstractScalarField

        discretise!(eqn, get_phi(eqn), config) # should this be float?
        apply_boundary_conditions!(eqn, BCs, nothing, time, config)
    end

    P = Preconditioner{T}(eqn.equation.A, eqn.equation.diag_nz)
    update_preconditioner!(P, mesh, config)
    return P
end

function update_preconditioner!(P::Preconditioner{NormDiagonal,M,PT,S}, mesh, config) where {M<:AbstractSparseArray,PT,S}
    # backend = _get_backend(mesh)

    (; hardware) = config
    (; backend, workgroup) = hardware
    
    A = P.A
    nzval_array = _nzval(A)
    colptr_array = _rowptr(A)

    storage = P.storage

    ndrange = _m(A)
    kernel! = _sized(update_NormDiagonal!, backend, workgroup, ndrange)
    kernel!(colptr_array, nzval_array, storage)
    # KernelAbstractions.synchronize(backend)
end

@kernel function update_NormDiagonal!(rowptr, nzval, storage)
    i = @index(Global)

    # @inbounds begin
        idx_start = rowptr[i]
        idx_next = rowptr[i+1]
        column_vals = @view nzval[idx_start:(idx_next-1)] 
        norm = norm_static(column_vals)
        storage[i] = one(norm)/norm
    # end
end

function update_preconditioner!(P::Preconditioner{Jacobi,M,PT,S}, mesh, config) where {M<:AbstractSparseArray,PT,S}
    (; backend, workgroup) = config.hardware
    (; dinv, diag_nz) = P.storage
    ndrange = length(dinv)
    kernel! = _sized(update_Jacobi!, backend, workgroup, ndrange)
    kernel!(_nzval(P.A), diag_nz, dinv)
end

@kernel function update_Jacobi!(nzval, diag_nz, dinv)
    i = @index(Global)

    @inbounds begin
        diagonal = abs(nzval[diag_nz[i]])
        dinv[i] = one(diagonal)/diagonal
    end
end

function diagonal_nz(A)
    backend = get_backend(A)
    rowptr, colval = _rowptr(A), _colval(A)
    m = length(rowptr) - 1
    diag_nz = KernelAbstractions.zeros(_active_backend(backend), eltype(rowptr), m)
    _diagonal_nz!(_setup(backend, 256, m)...)(diag_nz, rowptr, colval)
    diag_nz
end

@kernel function _diagonal_nz!(diag_nz, rowptr, colval)
    i = @index(Global)
    @inbounds diag_nz[i] = spindex(rowptr, colval, i, i)
end


update_preconditioner!(P::Preconditioner{DILU,M,PT,S},  mesh, config) where {M<:AbstractSparseArray,PT,S} =
begin
    update_dilu_diagonal!(P, mesh, config)
    nothing
end


function sparse_array_deconstructor_preconditioners(arr::SparseMatricesCSR.SparseMatrixCSR)
    (; colval, rowptr, nzval, m, n) = arr
    return colval, rowptr, nzval, m ,n
end

_m(A::SparseMatricesCSR.SparseMatrixCSR) = A.m
_n(A::SparseMatricesCSR.SparseMatrixCSR) = A.n

_m(A::SparseXCSR) = parent(A).m
_n(A::SparseXCSR) = parent(A).n

# DIAGONAL OPERATOR

# LinearOperators' opDiagonal applies the diagonal with a serial broadcast, once (Cg) or twice
# (Bicgstab) per Krylov iteration; threading it is worth 6% of every Krylov iteration.
function diagonal_operator(d::AbstractVector{T}) where T
    backend = get_backend(d)
    n = length(d)
    apply! = (res, v, α, β) -> begin
        kernel! = _diagonal_mul!(_setup(backend, 256, n)...)
        kernel!(res, d, v, α, β)
        res
    end
    LinearOperator{T,typeof(d)}(n, n, true, isreal(d), apply!, apply!, apply!)
end

# CPU rows in the Krylov vectors' static chunks, so each thread scales the rows it owns
function diagonal_operator(d::Vector{T}) where T
    n = length(d)
    apply! = (res, v, α, β) -> begin
        _foreach_chunk(n) do r
            @inbounds for i ∈ r
                res[i] = iszero(β) ? α*d[i]*v[i] : α*d[i]*v[i] + β*res[i]
            end
        end
        res
    end
    LinearOperator{T,typeof(d)}(n, n, true, isreal(d), apply!, apply!, apply!)
end

@kernel function _diagonal_mul!(res, d, v, α, β)
    i = @index(Global)

    @inbounds begin
        # res may hold garbage when β is zero, so the two cases cannot be merged
        res[i] = iszero(β) ? α*d[i]*v[i] : α*d[i]*v[i] + β*res[i]
    end
end

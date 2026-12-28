import LinearAlgebra.ldiv!, LinearAlgebra.\

export ldiv!

function extract_diagonal!(D, Di, A::AbstractSparseArray)
    (; nzval, n) = A
    launch!(_extract_diagonal!, n, D, Di, nzval)
end

@kernel function _extract_diagonal!(D, Di, nzval)
    i = @index(Global)
    
    @inbounds begin
        D[i] = nzval[Di[i]]
    end
end

# D[j] = a_jj - Σ_{i<j} a_ij a_ji/D[i]: row i ends D[i] and takes its part from the rows below
function update_dilu!((; A, dinv, Di)::DILUprecon)
    (; rowptr, colval, nzval, m) = A
    extract_diagonal!(dinv, Di, A)
    @inbounds for i ∈ 1:m
        dinv[i] = inv(dinv[i])
        for nzi ∈ Di[i] + 1:rowptr[i+1] - 1
            j = colval[nzi]
            nzj = spindex(rowptr, colval, j, i)
            iszero(nzj) || (dinv[j] -= nzval[nzi]*nzval[nzj]*dinv[i])
        end
    end
end

# Decomposition: L, U = strict lower/upper parts of A, D = DILU diagonal
# PL = (D + L)*D⁻¹, PU = (D + U)

function forward_substitution!(y, (; A, dinv, Di)::DILUprecon, b)
    (; rowptr, colval, nzval, n) = A
    @inbounds for i ∈ 1:n
        s = zero(eltype(dinv))
        for nzi ∈ rowptr[i]:Di[i] - 1
            j = colval[nzi]
            s += nzval[nzi]*y[j]*dinv[j]
        end
        y[i] = b[i] - s
    end
end

function backward_substitution!(x, (; A, dinv, Di)::DILUprecon, y)
    (; rowptr, colval, nzval, n) = A
    @inbounds for i ∈ n:-1:1
        s = zero(eltype(dinv))
        for nzi ∈ Di[i] + 1:rowptr[i+1] - 1
            s += nzval[nzi]*x[colval[nzi]]
        end
        x[i] = (y[i] - s)*dinv[i]
    end
end

# the substitutions run on the host, where the factors of a device matrix are
ldiv!(x, P::DILUprecon, b) = _substitute!(get_backend(x), x, P, b)
function _substitute!(::CPU, x, P, b)
    length(x) == length(b) == length(P.dinv) || throw(DimensionMismatch("DILU of $(length(P.dinv)) rows"))
    forward_substitution!(x, P, b)
    backward_substitution!(x, P, x)
end
function _substitute!(backend::GPU, x, P, b)
    xcpu = Vector(b)
    _substitute!(CPU(), xcpu, P, xcpu)
    KernelAbstractions.copyto!(backend, x, xcpu)
end

# the CSR matrix of a sparse matrix of any backend, on the host
host_csr(A) = sparsecsr(map(v -> adapt(CPU(), v), findnz(A))..., size(A, 1), size(A, 2))

# DILU of a device matrix: the factors of its host copy, whose values each update takes from the device
Preconditioner{DILU}(A::AbstractSparseArray) = begin
    S = Preconditioner{DILU}(SparseXCSR(host_csr(A))).storage
    Preconditioner{DILU,typeof(A),typeof(S),typeof(S)}(A,S,S)
end

update_preconditioner!(P::Preconditioner{DILU}, mesh) = begin
    host = P.storage.A
    host === P.A || KernelAbstractions.copyto!(CPU(), host.nzval, _nzval(P.A))
    update_dilu!(P.storage)
    nothing
end

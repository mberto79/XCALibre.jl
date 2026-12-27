# incomplete factors of a device matrix, in its pattern, and the solves with their two triangles
struct IncompleteFactors{F,TL,TU}
    P::F
    L::TL
    U::TU
end

# `factorise!(::Type{T}, A)`: the incomplete factorisation T of a device matrix in place, supplied by its backend
factorise!(::Type{T}, A) where T = error("$T is not implemented for a matrix of type $(typeof(A))")

# (triangle, diagonal, transpose) of the forward and the backward substitution
_triangles(::Type{IC0GPU}) = (('L', 'N', 'N'), ('L', 'N', 'T'))
_triangles(::Type{ILU0GPU}) = (('L', 'U', 'N'), ('U', 'N', 'N'))

Preconditioner{T}(A::AbstractSparseArray) where T<:Union{IC0GPU,ILU0GPU} = begin
    m, n = size(A)
    m == n || throw("Matrix not square")
    F = factorise!(T, copy(A))
    L, U = map(((uplo, diag, transa),) -> KP.TriangularOperator(F, uplo, diag; nrhs=1, transa), _triangles(T))
    S = IncompleteFactors(F, L, U)
    z = zeros_like(_nzval(A), n)
    P = LinearOperator(eltype(z), n, n, true, true, (y, x) -> (ldiv!(z, L, x); ldiv!(y, U, z); y))
    Preconditioner{T,typeof(A),typeof(P),typeof(S)}(A,P,S)
end

Preconditioner{T}(::SparseXCSR) where T<:Union{IC0GPU,ILU0GPU} =
    throw(ArgumentError("$(nameof(T))() needs a GPU backend; use DILU() or Jacobi() on the CPU"))

update_preconditioner!(precon::Preconditioner{T}, mesh) where T<:Union{IC0GPU,ILU0GPU} = begin
    (; P, L, U) = precon.storage
    _nzval(P) .= _nzval(precon.A)
    factorise!(T, P)
    KP.update!(L, P)
    KP.update!(U, P)
    nothing
end

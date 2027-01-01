export get_phi
export _A, _b
export _nzval, _colval, _rowptr
export get_sparse_fields
export XDir, YDir, ZDir, get_values
export get_backend

# a component of a vector; one type for the three, so that what is done for each compiles once
struct Direction
    value::Int
end
XDir() = Direction(1)
YDir() = Direction(2)
ZDir() = Direction(3)

## MODEL ACCESSORS

@inline get_phi(eqn::ModelEquation{T,M,E,S,P}) where {T,M,E,S,P} = begin 
    eqn.model.terms[1].phi
end

# the term of kind K (`Time`, `Laplacian`, `Divergence`, `Si`) in `terms` whatever its position; `nothing` if none
find_term(::Type{K}, terms::Tuple) where K = _find_term(K, terms...)
_find_term(::Type{K}) where K = nothing
_find_term(::Type{K}, t::Operator{<:Any,<:Any,<:Any,<:K}, rest...) where K = t
_find_term(::Type{K}, t, rest...) where K = _find_term(K, rest...)

## SPARSE MATRIX ACCESSORS

# Access Scalar Model Equation
@inline _A(eqn::ModelEquation{T,M,E,S,P}) where {T<:ScalarModel,M,E,S,P} = begin
    eqn.equation.A
end
@inline _b(eqn::ModelEquation{T,M,E,S,P}) where {T<:ScalarModel,M,E,S,P} = begin
    eqn.equation.b
end
@inline _b(eqn::ModelEquation{T,M,E,S,P},c::Nothing) where {T<:ScalarModel,M,E,S,P} = begin
    eqn.equation.b
end

# Access Vector Model Equation
@inline _A(eqn::ModelEquation{T,M,E,S,P}) where {T<:VectorModel,M,E,S,P} = begin
    eqn.equation.A
end
@inline _b(eqn::ModelEquation{<:VectorModel}) = ((; bx, by, bz) = eqn.equation; Columns((bx, by, bz)))
@inline _b(eqn::ModelEquation{<:VectorModel}, ::Nothing) = _b(eqn)
@inline function _b(eqn::ModelEquation{<:VectorModel}, c::Direction)
    (; bx, by, bz) = eqn.equation
    (bx, by, bz)[c.value]
end

@inline _nzval(A::SparseXCSR) = parent(A).nzval
@inline _rowptr(A::SparseXCSR) = parent(A).rowptr
@inline _colval(A::SparseXCSR) = parent(A).colval

@inline get_sparse_fields(A::SparseXCSR) = begin
    Acsr = parent(A)
    Acsr.nzval, Acsr.colval, Acsr.rowptr
end

# Sparse CSR (temporary hack)
@inline _nzval(A::SparseMatricesCSR.SparseMatrixCSR) = A.nzval
@inline _rowptr(A::SparseMatricesCSR.SparseMatrixCSR) = A.rowptr 
@inline _colval(A::SparseMatricesCSR.SparseMatrixCSR) = A.colval

@inline get_sparse_fields(A::SparseMatricesCSR.SparseMatrixCSR) = begin
    A.nzval, A.colval, A.rowptr
end

KernelAbstractions.get_backend(A::SparseMatricesCSR.SparseMatrixCSR) = CPU()

@inline get_values(phi::ScalarField, component::Nothing) = phi.values
@inline get_values(psi::VectorField, ::Nothing) = Columns(psi, Val(3))
@inline get_values(psi::VectorField, component::Direction) = (psi.x, psi.y, psi.z)[component.value].values
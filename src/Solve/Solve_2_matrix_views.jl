export diagonal, row_sum, neighbour_sum, rhs

# NEW SECTION: cell views of an assembled matrix

"""
    diagonal(eqn)

The diagonal coefficient `a_P` of each row of the assembled matrix of `eqn` (a `ModelEquation`), as a lazy
cell field.
"""
diagonal(eqn::ModelEquation) = MatrixDiagonal(_nzval(_A(eqn)), eqn.equation.diag_nz)

"""
    row_sum(eqn)

`a_P + Σ_N a_N`, the sum of each row of the assembled matrix of `eqn`, as a lazy cell field.
"""
row_sum(eqn::ModelEquation) = (A = _A(eqn); RowSum(_nzval(A), _rowptr(A)))

"""
    neighbour_sum(eqn, φ)

`Σ_N a_N φ_N`, the off-diagonal part of the product of the assembled matrix of `eqn` with the cell field `φ`
(a vector per cell for a vector field), as a lazy cell field.
"""
neighbour_sum(eqn::ModelEquation, φ) = (A = _A(eqn); NeighbourSum(_nzval(A), _colval(A), _rowptr(A), eqn.equation.diag_nz, φ))

"""
    rhs(eqn)

The right-hand side `b` of the assembled system of `eqn` (a vector per cell for a vector equation), as a lazy
cell field.
"""
rhs(eqn::ModelEquation{<:ScalarModel}) = eqn.equation.b
rhs(eqn::ModelEquation{<:VectorModel}) = (e = eqn.equation; RightHandSide(e.bx, e.by, e.bz))

struct MatrixDiagonal{V,D} <: AbstractScalarField
    nzval::V
    diag::D
end
Adapt.@adapt_structure MatrixDiagonal
Base.@propagate_inbounds Base.getindex(d::MatrixDiagonal, i::Integer) = d.nzval[d.diag[i]]
Base.length(d::MatrixDiagonal) = length(d.diag)

struct RowSum{V,R} <: AbstractScalarField
    nzval::V
    rowptr::R
end
Adapt.@adapt_structure RowSum
Base.@propagate_inbounds function Base.getindex(s::RowSum, i::Integer)
    (; nzval, rowptr) = s
    sum = zero(eltype(nzval))
    for k ∈ rowptr[i]:(rowptr[i+1] - 1)
        sum += nzval[k]
    end
    sum
end
Base.length(s::RowSum) = length(s.rowptr) - 1

# the full row product less the diagonal's share
struct NeighbourSum{V,C,R,D,F} <: AbstractField
    nzval::V
    colval::C
    rowptr::R
    diag::D
    field::F
end
Adapt.@adapt_structure NeighbourSum
Base.@propagate_inbounds function Base.getindex(s::NeighbourSum, i::Integer)
    (; nzval, colval, rowptr, diag, field) = s
    aP = nzval[diag[i]]
    sum = zero(aP*field[i])
    for k ∈ rowptr[i]:(rowptr[i+1] - 1)
        sum += nzval[k]*field[colval[k]]
    end
    sum - aP*field[i]
end
Base.length(s::NeighbourSum) = length(s.diag)

struct RightHandSide{V} <: AbstractField
    x::V
    y::V
    z::V
end
Adapt.@adapt_structure RightHandSide
Base.@propagate_inbounds Base.getindex(b::RightHandSide, i::Integer) = SVector(b.x[i], b.y[i], b.z[i])
Base.length(b::RightHandSide) = length(b.x)
Fields.arrays(b::RightHandSide) = (b.x, b.y, b.z)

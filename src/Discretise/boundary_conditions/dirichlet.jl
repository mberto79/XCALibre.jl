export Dirichlet

"""
    Dirichlet <: AbstractDirichlet

Dirichlet boundary condition model.

# Inputs
- `patch` name of the boundary patch, a symbol (e.g. `:inlet`)
- `value` Scalar or Vector value for Dirichlet boundary condition
"""
struct Dirichlet{P,V} <: AbstractDirichlet
    patch::P
    value::V
end
Adapt.@adapt_structure Dirichlet

@inline boundary_law(bc::Dirichlet, face, data, step) = Value(bc.value)

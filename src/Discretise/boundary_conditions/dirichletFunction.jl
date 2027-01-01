export XCALibreUserFunctor
export DirichletFunction

abstract type XCALibreUserFunctor end

"""
    DirichletFunction(patch, value) <: AbstractDirichlet

Dirichlet boundary condition defined with user-provided function.

# Input
- `patch` name of the boundary patch, a symbol (e.g. `:inlet`)
- `value` Custom function or struct (<:XCALibreUserFunctor) for Dirichlet boundary condition

# Function requirements

The function passed to this boundary condition must have the following signature:

    f(coords, time, index) = SVector{3}(ux, uy, uz)

For a vector-value field, or: 

    f(coords, time, index) = p::Number

for a scalar field. In both cases, `coords` is the coordinate vector of the face, `time` is the current time (or iteration counter in steady simulations), and `index` is the local face index from `1` to `N`, where `N` is the number of faces on the boundary. The function must return either a three-component `SVector` (StaticArrays.jl) or a plain numeric value, depending on whether the boundary condition represents a vector or scalar field.
"""
struct DirichletFunction{P,V} <: AbstractDirichlet
    patch::P
    value::V
end
units(::Type{<:DirichletFunction}) = (value=SI.of_field,)

adapt_value(value::XCALibreUserFunctor, mesh) = begin
    value
end

@inline boundary_law(bc::DirichletFunction, face, data, step) = Value(bc.value(face.centre, step.time, face.patch_index))

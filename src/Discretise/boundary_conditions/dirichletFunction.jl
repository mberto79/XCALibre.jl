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

@inline boundary_law(bc::DirichletFunction, face, data, step) = Value(at_face(bc.value, face, step))
# a value given as it is, or as a function of place, time and the index of the face on its patch
@inline at_face(value::Union{Number,SVector}, face, step) = value
@inline at_face(f, face, step) = f(face.centre, step.time, face.patch_index)

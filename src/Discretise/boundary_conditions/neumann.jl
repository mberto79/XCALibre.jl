export Neumann


"""
    Neumann <: AbstractNeumann

Neumann boundary condition model to set the face normal gradient at the boundary explicitly

# Inputs
- `patch` name of the boundary patch, a symbol (e.g. `:inlet`)
- `value` Scalar providing face normal gradient

# Example
    Neumann(:outlet, 0)
"""
struct Neumann{P,V} <: AbstractNeumann
    patch::P
    value::V
end
units(::Type{<:Neumann}) = (value=SI.of_field/SI.distance,)

@inline boundary_law(bc::Neumann, face, data, step) = Gradient(bc.value)

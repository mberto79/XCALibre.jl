export Neumann


"""
    Neumann <: AbstractNeumann

Neumann boundary condition model to set the face normal gradient at the boundary explicitly

# Inputs
- `ID` Name of the boundary given as a symbol (e.g. :inlet). Internally it gets replaced with the boundary index ID
- `value` Scalar providing face normal gradient

# Example
    Neumann(:outlet, 0)
"""
struct Neumann{I,V,R<:UnitRange} <: AbstractNeumann
    ID::I 
    value::V
    IDs_range::R
end
Adapt.@adapt_structure Neumann

@inline boundary_law(bc::Neumann, face, data, step) = Gradient(bc.value)

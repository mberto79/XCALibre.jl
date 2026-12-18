export Zerogradient


"""
    Zerogradient <: AbstractNeumann

Zerogradient boundary condition model *(explicitly applied to the boundary)*

# Input
- `ID` Name of the boundary given as a symbol (e.g. :inlet). Internally it gets replaced with the boundary index ID

# Example
    Zerogradient(:inlet)
"""
struct Zerogradient{I,V,R<:UnitRange} <: AbstractNeumann
    ID::I 
    value::V
    IDs_range::R
end
Adapt.@adapt_structure Zerogradient

Zerogradient(name::Symbol) = Zerogradient(name , 0)

@inline boundary_law(bc::Zerogradient, face, data, step) = Gradient(0)

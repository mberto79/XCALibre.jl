export Zerogradient


"""
    Zerogradient <: AbstractNeumann

Zerogradient boundary condition model *(explicitly applied to the boundary)*

# Input
- `patch` name of the boundary patch, a symbol (e.g. `:inlet`)

# Example
    Zerogradient(:inlet)
"""
struct Zerogradient{P,V} <: AbstractNeumann
    patch::P
    value::V
end
Adapt.@adapt_structure Zerogradient

Zerogradient(name::Symbol) = Zerogradient(name , 0)

@inline boundary_law(bc::Zerogradient, face, data, step) = Gradient(0)

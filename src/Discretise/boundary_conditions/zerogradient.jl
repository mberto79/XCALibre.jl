export Zerogradient


"""
    Zerogradient <: AbstractNeumann

The face takes the value of the cell: the condition of an outlet or a far field, which the flow leaves with the values it has.

On cells that are not orthogonal to the boundary, the zero normal gradient of a wall or a plane of symmetry is `Wall`, `Slip`, `Symmetry` or
`Neumann(patch, 0)`, exact there for a linear field.

# Input
- `patch` name of the boundary patch, a symbol (e.g. `:inlet`)

# Example
    Zerogradient(:outlet)
"""
struct Zerogradient{P,V} <: AbstractNeumann
    patch::P
    value::V
end

Zerogradient(name::Symbol) = Zerogradient(name , 0)

@maths boundary_law(::Zerogradient) = Gradient(0)
@inline share(::Zerogradient, r, face) = zero(face.delta)

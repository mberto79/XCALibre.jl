export Symmetry

"""
    Symmetry <: AbstractPhysicalConstraint

Symmetry boundary condition for vector and scalar fields. Scalars use an explicit
zero-normal-gradient condition. Vectors remove the face-normal component while
retaining both tangential components.

# Input
- `patch` name of the boundary patch, a symbol (e.g. `:inlet`)

# Example
    Symmetry(:freestream)
"""
struct Symmetry{P,V} <: AbstractPhysicalConstraint
    patch::P
    value::V
end
Adapt.@adapt_structure Symmetry

Symmetry(patch::Symbol) = Symmetry(patch, 0)

@inline boundary_law(bc::Symmetry, face, data, step) = Tangential()
carries_shear(::Symmetry) = false

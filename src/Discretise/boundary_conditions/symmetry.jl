export Symmetry

"""
    Symmetry <: AbstractPhysicalConstraint

Symmetry boundary condition for vector and scalar fields. Scalars use an explicit
zero-normal-gradient condition. Vectors remove the face-normal component while
retaining both tangential components.

# Input
- `ID` is the boundary name (for example, `:freestream`). It is replaced by the
  boundary index during boundary assignment.

# Example
    Symmetry(:freestream)
"""
struct Symmetry{I,V,R<:UnitRange} <: AbstractPhysicalConstraint
    ID::I
    value::V
    IDs_range::R
end
Adapt.@adapt_structure Symmetry

Symmetry(patch::Symbol) = Symmetry(patch, 0)

@inline boundary_law(bc::Symmetry, face, data, step) = Tangential()
carries_shear(::Symmetry) = false

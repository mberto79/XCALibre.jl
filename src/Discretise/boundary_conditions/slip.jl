export Slip

"""
    Slip <: AbstractPhysicalConstraint

Slip boundary condition for vector and scalar fields. Vectors keep both
tangential components and have the face-normal component removed, so the patch
is impermeable but exerts no tangential shear. Scalars use an explicit
zero-normal-gradient condition. Use `Wall` instead when the patch should apply
no-slip.

# Input
- `ID` is the boundary name (for example, `:plate`). It is replaced by the
  boundary index during boundary assignment.

# Example
    Slip(:plate)
"""
struct Slip{I,V,R<:UnitRange} <: AbstractPhysicalConstraint
    ID::I 
    value::V
    IDs_range::R
end
Adapt.@adapt_structure Slip

Slip(name::Symbol) = Slip(name, 0)

@inline boundary_law(bc::Slip, face, data, step) = Tangential()
carries_shear(::Slip) = false

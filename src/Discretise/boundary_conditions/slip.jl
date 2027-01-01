export Slip

"""
    Slip <: AbstractPhysicalConstraint

Slip boundary condition for vector and scalar fields. Vectors keep both
tangential components and have the face-normal component removed, so the patch
is impermeable but exerts no tangential shear. Scalars use an explicit
zero-normal-gradient condition. Use `Wall` instead when the patch should apply
no-slip.

# Input
- `patch` name of the boundary patch, a symbol (e.g. `:inlet`)

# Example
    Slip(:plate)
"""
struct Slip{P,V} <: AbstractPhysicalConstraint
    patch::P
    value::V
end

Slip(name::Symbol) = Slip(name, 0)

@maths boundary_law(::Slip) = Tangential()
carries_shear(::Slip) = false
impermeable(::Slip) = true

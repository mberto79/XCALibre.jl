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

Symmetry(patch::Symbol) = Symmetry(patch, 0)

@maths boundary_law(::Symmetry) = Tangential()
carries_shear(::Symmetry) = false
impermeable(::Symmetry) = true

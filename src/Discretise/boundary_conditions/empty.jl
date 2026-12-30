export Empty

#= NOTE: 
Interpolation for Empty boundaries is implemented as Neumann (zero gradient) for now.

This will probably need changing once a dedicated ZeroGradient BC type is implemented
=#

"""
    Empty <: AbstractPhysicalConstraint

Empty boundary condition model *(currently only configured for zero gradient)*

### Fields
- 'ID' -- Boundary ID
- `value` -- Scalar or Vector value for Empty boundary condition.
"""
struct Empty{P,V} <: AbstractPhysicalConstraint
    patch::P
    value::V
end

Empty(patch::Symbol) = Empty(patch, 0)

# zero gradient that adds nothing to any matrix; the face value is zero
@maths boundary_law(::Empty) = Gradient(0)
@inline lower(::Divergence, scheme, ::Empty, r, face, ϕ, φ, i) = (zero(ϕ), zero(ϕ))
@inline lower_bounded(::Empty, ::Gradient, face, ϕ, φ, i) = (zero(ϕ), zero(ϕ))
@inline face_value(::Empty, r, φP, face) = zero(φP)
@inline normal_gradient(::Empty, r, φP, face) = nothing
@inline share(::Empty, r, face) = zero(face.delta)
@inline explicit_flux(::TransposeStress, t, ::Empty, r, face) = nothing
@inline explicit_flux(::ElasticRest, t, ::Empty, r, face) = nothing
@inline explicit_flux(::CrossDiffusion, t, ::Empty, r, face) = nothing
carries_shear(::Empty) = false
out_of_plane(::Empty) = true

foam_patch_type(::Empty) = :empty

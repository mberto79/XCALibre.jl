export InletOutlet

"""
    InletOutlet <: AbstractBoundary

Zero gradient where the flow leaves the domain, the fixed `value` where it enters (backflow at an outlet,
entrainment at a far field). The flow direction at a face is the sign of the volume flux `phif`.

# Inputs
- `patch` name of the boundary patch, a symbol (e.g. `:outlet`)
- `value` the value on inflow (default 0)

# Example
    InletOutlet(:outlet, [0.0, 0.0, 0.0])
"""
struct InletOutlet{P,V} <: AbstractBoundary
    patch::P
    value::V
end
units(::Type{<:InletOutlet}) = (value=SI.of_field,)

InletOutlet(name::Symbol) = InletOutlet(name, 0)

# one response type for both directions, so no Union reaches the kernel
@maths boundary_law((; phif, value)::InletOutlet) = inlet_outlet(phif, value)
@inline inlet_outlet(flux::T, value) where T = flux < zero(T) ? Mixed(one(T), zero(T), value) : Mixed(zero(T), one(T), zero(value))

fixes_value(::InletOutlet) = false
@inline share(::InletOutlet, r, face) = zero(face.delta)
foam_patch_type(::InletOutlet) = :inletOutlet

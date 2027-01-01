export InletOutlet

"""
    InletOutlet <: AbstractBoundary

Zero gradient where the flow leaves the domain, the fixed `value` where it enters (backflow at an outlet,
entrainment at a far field). The flow direction at a face is the sign of the face flux `mdotf`.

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

dependencies(::Type{<:InletOutlet}) = (mdotf=:mdotf,)

# one response type for both directions, so no Union reaches the kernel
@inline function boundary_law(bc::InletOutlet, face, data, step)
    T = _float(face)
    inflow = (@inbounds data.mdotf[face.index]) < zero(T)
    inflow ? Mixed(one(T), zero(T), bc.value) : Mixed(zero(T), one(T), zero(bc.value))
end

fixes_value(::InletOutlet) = false
foam_patch_type(::InletOutlet) = :inletOutlet

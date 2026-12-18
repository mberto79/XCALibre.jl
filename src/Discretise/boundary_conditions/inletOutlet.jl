export InletOutlet

"""
    InletOutlet <: AbstractBoundary

Zero gradient where the flow leaves the domain, the fixed `value` where it enters (backflow at an outlet,
entrainment at a far field). The flow direction at a face is that of the velocity `U` in its cell.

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

InletOutlet(name::Symbol) = InletOutlet(name, 0)

dependencies(::Type{<:InletOutlet}) = (U=:U,)

# one response type for both directions, so no Union reaches the kernel
@inline function boundary_law(bc::InletOutlet, face, data, step)
    T = _float(face)
    inflow = (@inbounds data.U[face.cell]) ⋅ face.normal < zero(T)
    inflow ? Mixed(one(T), zero(T), bc.value) : Mixed(zero(T), one(T), zero(bc.value))
end

fixes_value(::InletOutlet) = false
foam_patch_type(::InletOutlet) = :inletOutlet

export Robin

struct RobinValue{A,B,V}
    a::A
    b::B
    value::V
end
units(::Type{<:RobinValue}) = (a=SI.dimensionless, b=SI.distance, value=SI.of_field)
# `a` may carry a dimension (a heat transfer coefficient), which `b` and `value` then share; `value` is no absolute
# value, so no affine units
function to_si(r::RobinValue, field, name)
    Da = something(si_dimension(r.a), SI.dimensionless)
    RobinValue(to_si(r.a, Da, "$name `a`"), to_si(r.b, Da*SI.distance, "$name `b`"),
        to_si(r.value, field === nothing ? nothing : SI.Difference(Da*field), "$name `value`"))
end
Adapt.@adapt_structure RobinValue

"""
    Robin <: AbstractBoundary

Robin (mixed) boundary condition `a·φ + b·∇φ·n = value` for scalar fields. `a=1, b=0` recovers `Dirichlet` and `a=0, b=1` recovers `Neumann`. Not supported by the density-based (Godunov) solver (`run!` throws an `ArgumentError`).

# Inputs
- `patch` name of the boundary patch, a symbol (e.g. `:inlet`)
- `a` coefficient of the boundary value (default 1)
- `b` coefficient of the face normal gradient (default 0), in the units of `a` times a length
- `value` right-hand side of the constraint (default 0), in the units of `a` times those of the field

# Example
    Robin(:wall, a=1.0, b=0.5, value=10.0)
"""
struct Robin{P,V} <: AbstractBoundary
    patch::P
    value::V
end

Robin(name::Symbol; a=1.0, b=0.0, value=0.0) = begin
    iszero(a) && iszero(b) && throw(ArgumentError("Robin(:$name): `a` and `b` cannot both be zero"))
    Robin(name, RobinValue(a, b, value))
end

adapt_value(value::RobinValue, mesh) = begin
    F = value_type(mesh)
    RobinValue(F(value.a), F(value.b), F(value.value))
end

# φf = (value·δ + b·φP)/(a·δ + b), so ∇φ·n = (value - a·φP)/(a·δ + b)

@inline boundary_law(bc::Robin, face, data, step) = Mixed(bc.value.a, bc.value.b, bc.value.value)

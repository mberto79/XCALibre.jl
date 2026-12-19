export Box, Sphere, PotentialFlow

"""
    Box(lo, hi; inside, outside=0.0)

An initial value, `Configuration(initial=(alpha = Box(...),))`: `inside` at the cells whose centre lies in
the axis-aligned box from corner `lo` to corner `hi` (bounds included), `outside` elsewhere.
"""
struct Box{V,T}
    lo::V
    hi::V
    inside::T
    outside::T
end
Box(lo, hi; inside, outside=zero(inside)) =
    Box(SVector{3}(float.(lo)), SVector{3}(float.(hi)), promote(_value(inside), _value(outside))...)
units(::Type{<:Box}) = (lo=SI.distance, hi=SI.distance, inside=SI.of_field, outside=SI.of_field)
(b::Box)(x) = all(b.lo .<= x .<= b.hi) ? b.inside : b.outside

"""
    Sphere(centre, radius; inside, outside=0.0)

An initial value: `inside` at the cells whose centre lies within `radius` of `centre` (bound included),
`outside` elsewhere. A centre of two coordinates gives a circle in the x-y plane.
"""
struct Sphere{V,R,T}
    centre::V
    radius::R
    inside::T
    outside::T
end
Sphere(centre, radius; inside, outside=zero(inside)) =
    Sphere(SVector{length(centre)}(float.(centre)), float(radius), promote(_value(inside), _value(outside))...)
units(::Type{<:Sphere}) = (centre=SI.distance, radius=SI.distance, inside=SI.of_field, outside=SI.of_field)
(s::Sphere{<:SVector{N}})(x) where N = norm(x[SOneTo(N)] - s.centre) <= s.radius ? s.inside : s.outside
_value(x::Number) = float(x)
_value(x::AbstractVector) = SVector{3}(float.(x))

"""
    PotentialFlow(; ncorrectors=0, from_rest=true)

The initial velocity, `initial = (U = PotentialFlow(),)`: the divergence-free potential flow of the velocity
and pressure boundary conditions, solved at bind with the solver settings of `p`.
"""
@kwdef struct PotentialFlow
    ncorrectors::Int = 0
    from_rest::Bool = true
end

# a cell field from an initial value: a number, a vector, or a function of the cell centre `x::SVector{3}`
initial_value!(mesh, φ, value::Union{Number,AbstractVector}) = initialise!(φ, value)
initial_value!(mesh, φ, f) = initialise!(mesh, φ, (x, y, z) -> f(SVector(x, y, z)))

export RotatingWall

"""
    RotatingWall(patch; omega, axis, origin=(0, 0, 0))
    RotatingWall(patch; rpm, axis, origin=(0, 0, 0))

No-slip wall rotating about `axis` through `origin`, at the angular velocity `omega` (rad/s, or a quantity such
as `100u"rpm"`) or `rpm` revolutions per minute. Vector fields only.

# Example
    RotatingWall(:inner_wall; rpm=100, axis=(0, 0, 1))
"""
struct RotatingWall{P,V} <: AbstractPhysicalConstraint
    patch::P
    value::V
end

@kwdef struct RotatingWallValue{C,A,F}
    origin::C
    axis::A
    omega::F
end
units(::Type{<:RotatingWallValue}) = (origin=SI.distance, axis=SI.dimensionless, omega=SI.frequency)

@inline (value::RotatingWallValue)(face) = -value.omega*(face.centre - value.origin) × value.axis

convert_value(::Type{E}, v::RotatingWallValue) where E =
    (F = eltype(E); RotatingWallValue(SVector{3,F}(v.origin), SVector{3,F}(v.axis), F(v.omega)))

function RotatingWall(name::Symbol; axis, origin=InSI((0, 0, 0)), rpm=nothing, omega=nothing, centre=nothing)
    centre === nothing || throw(ArgumentError("RotatingWall(centre=...) is `origin`, as for every rotation"))
    (rpm === nothing) == (omega === nothing) && throw(ArgumentError("RotatingWall takes one of `omega` (rad/s) and `rpm`"))
    has_units(rpm) && throw(ArgumentError("RotatingWall: `rpm` is a number of revolutions per minute; give a quantity as `omega` (omega=100u\"rpm\")"))
    length(axis) == 3 || throw(ArgumentError("RotatingWall: give `axis` as a 3-vector"))
    all(iszero, axis) && throw(ArgumentError("RotatingWall: `axis` is zero"))
    RotatingWall(name, RotatingWallValue(origin, normalize(SVector{3}(float.(axis))), omega === nothing ? InSI(2π*rpm/60) : omega))
end

@inline boundary_law(bc::RotatingWall, face, data, step) = Value(bc.value(face))
impermeable(::RotatingWall) = true
iswall(::RotatingWall) = true

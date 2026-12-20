export RotatingWall

"""
    RotatingWall(patch; omega, centre, axis)
    RotatingWall(patch; rpm, centre, axis)

No-slip wall rotating about `axis` through `centre`, at the angular velocity `omega` (rad/s, or a quantity such
as `100u"rpm"`) or `rpm` revolutions per minute. Vector fields only.

# Example
    RotatingWall(:inner_wall, rpm=100, centre=[0,0,0], axis=[0,0,1])
"""
struct RotatingWall{P,V} <: AbstractPhysicalConstraint
    patch::P
    value::V
end

@kwdef struct RotatingWallValue{C,A,F}
    centre::C
    axis::A
    omega::F
end
units(::Type{<:RotatingWallValue}) = (centre=SI.distance, axis=SI.dimensionless, omega=SI.frequency)

@inline (value::RotatingWallValue)(face) = -value.omega*(face.centre - value.centre) × value.axis

adapt_value(value::RotatingWallValue, mesh) = begin
    F = value_type(mesh)
    (; centre, axis, omega) = value
    @assert length(centre) == 3 "Centre must be provided as a vector e.g. [0,0,0]"
    @assert length(axis) == 3 "axis must be provided as a vector e.g. [1,0,0]"
    RotatingWallValue(centre=SVector{3,F}(centre), axis=SVector{3,F}(normalize(SVector{3}(float.(axis)))), omega=F(omega))
end

function RotatingWall(name::Symbol; centre, axis, rpm=nothing, omega=nothing)
    (rpm === nothing) == (omega === nothing) && throw(ArgumentError("RotatingWall takes one of `omega` (rad/s) and `rpm`"))
    has_units(rpm) && throw(ArgumentError("RotatingWall: `rpm` is a number of revolutions per minute; give a quantity as `omega` (omega=100u\"rpm\")"))
    RotatingWall(name, RotatingWallValue(centre, axis, omega === nothing ? InSI(2π*rpm/60) : omega))
end

@inline boundary_law(bc::RotatingWall, face, data, step) = Value(bc.value(face))
impermeable(::RotatingWall) = true
iswall(::RotatingWall) = true

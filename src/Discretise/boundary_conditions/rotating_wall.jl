export RotatingWall

"""
    RotatingWall <: AbstractPhysicalConstraint

RotatingWall boundary condition model for no-slip  for rotating RotatingWalls (rotating around an axis). It has been strictly implemented to work with vectors only. 

# Inputs
- `rpm` provides the rotating speed (internally converted to radian/second)
- `centre` vector indicating the location of the rotation centre e.g. [0,0,0]
- `axis` unit vector indicating the rotation axis e.g. [1,0,0]

# Example
    RotatingWall(:inner_wall, rpm=100, centre=[0,0,0], axis=[0,0,1])
"""
struct RotatingWall{I,V,R<:UnitRange} <: AbstractPhysicalConstraint
    ID::I 
    value::V
    IDs_range::R
end
Adapt.@adapt_structure RotatingWall

@kwdef struct RotatingWallValue{V,F}
    centre::V 
    axis::V 
    rpm::F 
end

@inline (value::RotatingWallValue)(face) = begin
    (; centre, axis, rpm) = value 
    omega = 2π*rpm/60 
    velocity = -omega*(face.centre - centre) × axis # /norm(axis)
    return velocity
end

adapt_value(value::RotatingWallValue, mesh) = begin
    F = value_type(mesh)
    (; centre, axis, rpm) = value 
    @assert length(centre) == 3 "Centre must be provided as a vector e.g. [0,0,0]"
    @assert length(axis) == 3 "axis must be provided as a vector e.g. [1,0,0]"
    centre = SVector{3,F}(centre)
    axis = SVector{3,F}(axis)
    RotatingWallValue(centre=centre, axis=axis, rpm=F(rpm))
end

RotatingWall(name::Symbol; centre, axis, rpm) = begin
    RotatingWall(name, RotatingWallValue(centre, axis, rpm))
end

@inline boundary_law(bc::RotatingWall, face, data, step) = Value(bc.value(face))
impermeable(::RotatingWall) = true
iswall(::RotatingWall) = true

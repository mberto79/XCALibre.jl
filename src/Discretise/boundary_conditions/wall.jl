export Wall

"""
    Wall <: AbstractPhysicalConstraint

Wall boundary condition model for no-slip  or moving walls (linear motion). It should be applied to the velocity vector, and in most cases, its scalar variant should be applied to scalars.

# Inputs
- `patch` name of the boundary patch, a symbol (e.g. `:inlet`)
- `value` should be given as a vector for the velocity e.g. [10,0,0]. For scalar fields such as the pressure the value entry can be omitted or set to zero explicitly.

# Examples
    Wall(:plate, [0, 0, 0]) # no-slip wall condition for velocity
    Wall(:plate) # corresponding definition for scalars, e.g. pressure
    Wall(:plate, 0) # alternative definition for scalars, e.g. pressure
"""
struct Wall{P,V} <: AbstractPhysicalConstraint
    patch::P
    value::V
end
units(::Type{<:Wall}) = (value=SI.of_field,)

Wall(name::Symbol) = Wall(name, 0)

# a velocity value is a no-slip or moving wall; on a scalar the wall is zero gradient
@inline boundary_law(bc::Wall{<:Any,<:SVector}, face, data, step) = Value(bc.value)
@inline boundary_law(bc::Wall{<:Any,<:Number}, face, data, step) = Gradient(0)
impermeable(::Wall) = true
# Wall(:wall) is zero gradient on a scalar field; a non-zero value there has no meaning
specialise(bc::Wall{<:Any,<:Number}, E::Type{<:Number}) = iszero(bc.value) ? (@set bc.value = zero(E)) :
    throw(BoundaryValueError(bc.value, E))
iswall(::Wall) = true

foam_patch_type(::Wall{<:Any,<:SVector}) = :fixedValue

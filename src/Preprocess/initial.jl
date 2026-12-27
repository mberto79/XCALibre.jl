export PotentialFlow, FromSimulation, FromFile

# an initial value: `inside` at the cells whose centre lies in `shape` (bounds included), `outside` elsewhere
struct ShapeValue{S,I,O}
    shape::S
    inside::I
    outside::O
end
Mesh.shape_value(shape; inside, outside=zero(inside)) = ShapeValue(shape, _value(inside), _value(outside))
units(::Type{<:ShapeValue}) = (inside=SI.of_field, outside=SI.of_field)
units(::Type{<:Union{Box,Rectangle}}) = (lo=SI.distance, hi=SI.distance)
units(::Type{<:Sphere}) = (centre=SI.distance, radius=SI.distance)
units(::Type{<:Circle}) = (centre=SI.distance, radius=SI.distance, inner=SI.distance)
units(::Type{<:Cylinder}) = (p1=SI.distance, p2=SI.distance, radius=SI.distance, inner=SI.distance)
units(::Type{<:Cone}) = (p1=SI.distance, p2=SI.distance, r1=SI.distance, r2=SI.distance)
(v::ShapeValue)(x) = inside(v.shape, x) ? v.inside : v.outside
_value(x::Number) = float(x)
_value(x::AbstractVector) = Mesh._point(x)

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
initial_value!(mesh, φ, value::NTuple{3,Number}) = initialise!(φ, SVector(value))
initial_value!(mesh, φ, f) = initialise!(mesh, φ, (x, y, z) -> _value(f(SVector(x, y, z))))

"""
    FromSimulation(sim)

The start of a case taken from a finished simulation `sim` on the same mesh, `initial = FromSimulation(sim)`:
every field both cases have starts at its value in `sim` (a steady solution starting a transient run, say), on
any backend; the face fluxes are then rebuilt from these fields, and the fields `sim` lacks start at zero.
"""
struct FromSimulation{S}
    sim::S
end

"""
    FromFile(dir)

Initial values read from the OpenFOAM time directory `dir`, the output of `Output(format=OpenFOAM())` or an OpenFOAM
case on the same mesh (binary or ASCII): `initial = FromFile(dir)` starts every cell field the directory holds, or
per field, `initial = (U = FromFile(dir), p = 0)`. A decomposed run reads its `processor<rank>` part beside `dir`.
"""
struct FromFile
    dir::String
end

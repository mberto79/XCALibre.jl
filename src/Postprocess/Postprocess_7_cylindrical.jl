export CylindricalVelocity

struct CylindricalVelocity{A,O} <: AbstractMonitor
    field::Symbol
    name::String
    axis::A
    origin::O
end

"""
    CylindricalVelocity(field::Symbol=:U; axis, origin=(0, 0, 0), name="Up", start=nothing, stop=nothing, every=nothing)

The vector field `field` in cylindrical components about `axis` through `origin`: radial, tangential (positive turning
about `axis` by the right-hand rule) and axial, written with the results as the field `name`; on the axis the radial
and tangential components are zero. The polar view of a rotating zone ([`RotatingZone`](@ref XCALibre.ReferenceFrames.RotatingZone)). Given to
`Simulation(model, config; monitors=...)`.
"""
CylindricalVelocity(field::Union{Symbol,AbstractField}=:U; axis, origin=(0, 0, 0), name="Up", schedule...) =
    Recorded(CylindricalVelocity(_by_name(:CylindricalVelocity, field), String(name), axis, origin); schedule...)
units(::Type{<:CylindricalVelocity}) = (axis=SI.dimensionless, origin=SI.distance)

fields(m::CylindricalVelocity) = NamedTuple{(Symbol(m.name),)}((FieldSpec(Like{m.field}),))
setup(m::CylindricalVelocity, state) = (Up=state[Symbol(m.name)], source=_vector(m, _source(m, state.region)))

function update!((; params, region, Up, source)::Bound{<:CylindricalVelocity})
    T = eltype(Up.x.values)
    a, x0, centre = normalize(SVector{3,T}(params.axis)), SVector{3,T}(params.origin), mesh(region).cell_centre
    foreach_cell(Up) do i
        Up[i] = cylindrical(source[i], centre[i] - x0, a)
    end
end

# (u·e_r, u·e_θ, u·a), e_r the unit radius of r off the unit axis a, e_θ = a × e_r
@inline function cylindrical(u, r, a)
    e_r = radial_direction(r, a)
    SVector(u ⋅ e_r, u ⋅ (a × e_r), u ⋅ a)
end

export CylindricalVelocity

struct CylindricalVelocity{F,A,O,T,S} <: AbstractMonitor
    field::F
    name::String
    axis::A
    origin::O
    start
    stop
    every
    Up::T
    source::S
end

"""
    CylindricalVelocity(field::Symbol=:U; axis, origin=(0, 0, 0), name="Up", start=nothing, stop=nothing, every=nothing)

The vector field `field` in cylindrical components about `axis` through `origin`: radial, tangential (positive turning
about `axis` by the right-hand rule) and axial, written with the results as the field `name`; on the axis the radial
and tangential components are zero. The polar view of a rotating zone ([`RotatingZone`](@ref XCALibre.ReferenceFrames.RotatingZone)). Given to
`Simulation(model, config; monitors=...)`.
"""
CylindricalVelocity(field::Union{Symbol,AbstractField}=:U; axis, origin=(0, 0, 0), name="Up", start=nothing, stop=nothing,
        every=nothing) =
    CylindricalVelocity(_by_name(:CylindricalVelocity, field), String(name), axis, origin, start, stop, every, nothing, nothing)
units(::Type{<:CylindricalVelocity}) = (axis=SI.dimensionless, origin=SI.distance)

fields(m::CylindricalVelocity) = NamedTuple{(Symbol(m.name),)}((FieldSpec(Like{_source(m)}),))
setup(m::CylindricalVelocity, region) = CylindricalVelocity(m.field, m.name, m.axis, m.origin, m.start, m.stop, m.every,
    shared_field(region, Symbol(m.name)), _vector_field(m, _monitor_field(region, m)))

function update!(m::CylindricalVelocity, region)
    (; Up, source) = m
    T = eltype(Up.x.values)
    a, x0, centre = normalize(SVector{3,T}(m.axis)), SVector{3,T}(m.origin), mesh(region).cell_centre
    foreach_cell(Up) do i
        Up[i] = cylindrical(source[i], centre[i] - x0, a)
    end
end

# (u·e_r, u·e_θ, u·a), e_r the unit radius of r off the unit axis a, e_θ = a × e_r
@inline function cylindrical(u, r, a)
    e_r = radial_direction(r, a)
    SVector(u ⋅ e_r, u ⋅ (a × e_r), u ⋅ a)
end

outputs(m::CylindricalVelocity) = (m.name => m.Up,)

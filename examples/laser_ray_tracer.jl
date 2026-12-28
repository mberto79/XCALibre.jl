# A laser beam traced over the surface of a melt: a model written on the public contracts, used by 2D_laser_melting.jl.
# Every rank traces every ray over the whole surface and keeps what its own cells absorb, so no ray crosses ranks.
using XCALibre, LinearAlgebra, StaticArrays, KernelAbstractions
import XCALibre.ModelFramework: fields, update!, slot, sources, max_dt, set!

"""
    LaserRayTracer(; power, spot_radius, position, direction, absorptivity, rays=1000, reflections=20)

A Gaussian beam of `power` (W, or W per metre of depth on a 2D mesh) and `1/e²` radius `spot_radius` (m), centred at
`position(t)` and travelling along `direction`. A ray leaves the fraction `absorptivity` of its power at each specular
reflection on the surface `α = 0.5` of the first phase; what is left after `reflections` of them, or where a ray meets
no surface, escapes (`escaped_power`).
"""
struct LaserRayTracer{T,F} <: AbstractModel
    power::T
    spot_radius::T
    position::F
    direction::SVector{3,T}
    absorptivity::T
    rays::Int
    reflections::Int
end
LaserRayTracer(; power, spot_radius, position, direction, absorptivity, rays=1000, reflections=20) =
    LaserRayTracer(Float64(power), Float64(spot_radius), position, normalize(SVector{3,Float64}(direction)), Float64(absorptivity), rays, reflections)

fields(::LaserRayTracer) = (q_laser=FieldSpec(ScalarField; solved=false, predicted=false), escaped_power=ScalarSpec())
slot(::LaserRayTracer) = AfterPhase()
sources(::LaserRayTracer, physics) = (T=ProportionalTo(:q_laser),)
# half a spot of travel per step
function max_dt(m::Bound{<:LaserRayTracer})
    (; position, spot_radius) = m.params
    t, dt = m.region.clock.time, 1e-3*spot_radius
    0.5*spot_radius/max(norm(position(t + dt) .- position(t))/dt, eps())
end

# the rays and what each cell they meet absorbs, made once
function traced(laser, region)
    mesh = XCALibre.Simulate.mesh(region)
    T, backend, slots = eltype(mesh.cell_volume), get_backend(mesh.cell_volume), laser.rays*laser.reflections
    list(E, n) = KernelAbstractions.zeros(backend, E, n)
    offsets, powers = beam(laser, XCALibre.Mesh._mesh_dim(mesh) == 2)
    (; facets=interface_facets(region), offsets=copyto!(list(SVector{3,T}, laser.rays), SVector{3,T}.(offsets)),
        powers=copyto!(list(T, laser.rays), T.(powers)), cell=list(Int32, slots), absorbed=list(T, slots), escaped=list(T, laser.rays),
        flat=XCALibre.Mesh._mesh_dim(mesh) == 2)
end

# the rays about the axis of the beam out to 1.5 radii, evenly spread, and their powers
function beam(laser, flat)
    (; direction, spot_radius, rays, power) = laser
    R = 1.5*spot_radius
    across = flat ? cross(SVector(0.0, 0.0, 1.0), direction) : normalize(cross(direction, abs(direction[1]) < 0.9 ? SVector(1.0, 0.0, 0.0) : SVector(0.0, 1.0, 0.0)))
    golden = π*(3 - sqrt(5))
    offsets = map(1:rays) do k
        flat && return R*((2k - 1)/rays - 1)*across
        R*sqrt((k - 0.5)/rays)*(cos(golden*k)*across + sin(golden*k)*cross(direction, across))
    end
    w = [exp(-2*(norm(x)/spot_radius)^2) for x ∈ offsets]
    offsets, power*w/sum(w)
end

# the surface where the volume fraction this pass has just advanced puts it, every ray over it, and the power their cells absorb per volume
@maths function update!((; q_laser, escaped_power, alpha, volume, time, self)::LaserRayTracer)
    beam = once(traced, self.params, self.region)
    interface_facets!(self.region, beam.facets, alpha, grad(alpha))
    gather!(self.region, beam.facets)
    trace!(beam, self.params, time)
    sum_by_cell!(q_laser, beam.cell, beam.absorbed)
    q_laser ./= volume
    escaped_power .= $(sum(beam.escaped))
end

function trace!((; facets, offsets, powers, cell, absorbed, escaped, flat), params, time)
    (; centre, normal, area) = facets
    T, surface, reflections = eltype(powers), facets.cell, params.reflections
    start, direction = SVector{3,T}(params.position(time[])), SVector{3,T}(params.direction)
    absorptivity = T(params.absorptivity)
    foreach_cell(escaped) do ray
        x, d, power, slots = start + offsets[ray], direction, powers[ray], (ray - 1)*reflections .+ (1:reflections)
        for slot ∈ slots
            cell[slot] = 0
        end
        for slot ∈ slots
            k, distance = first_hit(x, d, centre, normal, area, flat)
            k == 0 && break
            cell[slot], absorbed[slot] = surface[k], absorptivity*power
            power -= absorbed[slot]
            x += distance*d
            d -= 2*(d⋅normal[k])*normal[k]
        end
        escaped[ray] = power
    end
end

# the nearest facet a ray meets from outside, and its distance. A facet is a disc (a strip on a 2D mesh) half as wide again
# as its area asks, so that the facets of a curved surface leave no gaps; the nearest one takes the ray
@inline function first_hit(x, d, centre, normal, area, flat)
    k, nearest = 0, typemax(eltype(d))
    for i ∈ eachindex(area)
        towards = d⋅normal[i]
        towards < 0 || continue
        distance = ((centre[i] - x)⋅normal[i])/towards
        0 < distance < nearest || continue
        r = x + distance*d - centre[i]
        width = flat ? (oftype(distance, 0.75)*area[i])^2 : oftype(distance, 2.25/π)*area[i]
        r⋅r <= width && ((k, nearest) = (i, distance))
    end
    k, nearest
end

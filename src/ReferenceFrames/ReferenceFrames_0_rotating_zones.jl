export RotatingZone

"""
    RotatingZone(group; omega, axis, origin=(0, 0, 0))

The cell group `group` ([`add_cellgroup!`](@ref)) rotating at `omega` (rad/s) about `axis` through `origin`, given as a
source of the momentum equation: `Physics(sources = (U = (RotatingZone(:fan; omega=100, axis=(0, 0, 1)),),))`. The flow
is solved there in the rotating frame with the absolute velocity (MRF), by any pressure-based algorithm: the zone adds
the Coriolis source `-ρ Ω × U` to the momentum equation, the fluxes of its faces (a face of the zone when either cell is)
are relative to the frame, `(U_f - Ω × r_f)·S_f`, and with `SensibleEnthalpy` the work `-(Ω × r)·∇p` conserves the
rothalpy (the internal energy needs none). A wall in the zone moves with it (`RotatingWall` on `U`) or is a surface of revolution about the axis, as is
the boundary of the group: a stationary wall, slip or symmetry plane in the zone would pass the relative flux.
"""
struct RotatingZone{G,W,A,O} <: AbstractSource
    group::G
    omega::W
    axis::A
    origin::O
end
function RotatingZone(group::Symbol; omega, axis, origin=(0, 0, 0), kwargs...)
    isempty(kwargs) || throw(ArgumentError("RotatingZone takes no $(join(keys(kwargs), ", ")): a rotating zone is a cell " *
        "group, `add_cellgroup!(mesh, :$group, Cylinder(p1, p2, radius))` (or `Circle(centre, radius)` in 2D), then " *
        "`RotatingZone(:$group; omega, axis, origin)`"))
    RotatingZone(group, omega, axis, origin)
end
units(::Type{<:RotatingZone}) = (omega=SI.frequency, axis=SI.dimensionless, origin=SI.distance)

# the rotating frame in precision T: Ω and the origin; f(x) is the velocity Ω × (x - origin) of the frame at x
struct Frame{V}
    Ω::V
    origin::V
end
Frame(z::RotatingZone, T) = Frame(SVector{3,T}(z.omega*normalize(SVector{3}(float.(z.axis)))), SVector{3,T}(z.origin))
@inline (f::Frame)(x) = f.Ω × (x - f.origin)

# NEW SECTION: the momentum source

# -ρ Ω × U as Sp = -ρ [Ω]×, whose zero diagonal leaves it explicit; `density` is Val(:rho) when the momentum is ρU
struct Coriolis{G,V,D} <: AbstractSource
    group::G
    Ω::V
    density::D
end
ModelFramework.dependencies(::Type{<:Coriolis{G,V,Val{:rho}}}) where {G,V} = (rho=:rho,)
@inline ModelFramework.source(c::Coriolis, cell, data, step) =
    (zero(c.Ω), -_density(c.density, data, cell)*cross_matrix(c.Ω))
@inline _density(::Val{:rho}, data, cell) = data.rho[cell]
@inline _density(::Nothing, data, cell) = true

function Equations.bind_source(z::RotatingZone, region, b, φ, N, owner)
    ρ = ModelPhysics.momentum_density(ModelFramework.params(region.models.flow))
    Ω = Frame(z, value_type(region_mesh(region))).Ω
    Equations.bind_source(Coriolis(z.group, Ω, isnothing(ρ) ? nothing : Val(ρ)), region, b, φ, N, owner)
end

# NEW SECTION: the energy source

# -(Ω × r)·∇p, the work of the pressure on the frame, with which the total enthalpy keeps the rothalpy; the internal
# energy, which carries no kinetic energy, takes none
struct RothalpyWork{G,F} <: AbstractSource
    group::G
    frame::F
end
ModelFramework.dependencies(::Type{<:RothalpyWork}) = (gradp=grad(:p),)
@inline ModelFramework.source(w::RothalpyWork, cell, data, step) =
    (-w.frame(data.centre[cell]) ⋅ data.gradp[cell], zero(eltype(w.frame.Ω)))

function Simulate.implied_sources(z::RotatingZone, m::Physics, name)
    (isnothing(m.flow) || isnothing(m.energy)) && return ()
    ModelFramework.params(m.energy) isa SensibleEnthalpy || return ()
    name === ModelPhysics.energy_variable(ModelFramework.params(m.energy)) || return ()
    (RothalpyWork(z.group, Frame(z, value_type(m.domain))),)
end

# NEW SECTION: the frame flux

Simulate.moves_frame(::RotatingZone) = true
function Simulate.frame_flux!(flux, z::RotatingZone, mesh)
    k, groups, u = cellgroup_index(mesh, z.group), mesh.cell_group, Frame(z, eltype(flux.values))
    (; face_ownerCells, face_centre, face_normal, face_area) = mesh
    v = flux.values
    foreach_face(flux) do f
        if in_cellgroup(groups, face_ownerCells[f], k)
            v[f] = u(face_centre[f]) ⋅ (face_area[f]*face_normal[f])
        end
    end
end

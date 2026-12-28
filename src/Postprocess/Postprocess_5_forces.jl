export Forces, forces, SurfaceAverage, SurfaceIntegral, HeatFlow, PatchField

# NEW SECTION. Forces on patches

const PatchNames = Union{Symbol,Tuple,AbstractVector} # one patch or several

"""
    Forces(patch; rho=nothing, p_ref=0, point=[0, 0, 0], every=Iterations(1), start=nothing, stop=nothing,
        name=nothing, format=CSV())

Monitor of the force on `patch`, or on the sum of a tuple of patches: pressure force `Fp`, viscous force `Fv`
and the moment `M` of their sum about `point`, columns `Fpx … Mz`. The pressure force integrates
`ρ (p - p_ref)` at the faces; `rho` scales a kinematic pressure (incompressible runs,
default the fluid's density) and is not applied where `p` is absolute. The viscous force integrates the stress the momentum
equation applies at the face ([`ViscousTraction`](@ref)). Series `postProcessing/forces_<patch>.csv`; [`forces`](@ref) gives the same
numbers after the run.
"""
struct Forces{P,R,T,X} <: AbstractMonitor
    patch::P
    rho::R
    p_ref::T
    point::X
end
Forces(patch::PatchNames; rho=nothing, p_ref=0.0, point=SVector(0.0, 0.0, 0.0), schedule...) =
    Recorded(Forces(_patches(patch), rho, p_ref, Tuple(point)); schedule...)
units(::Type{<:Forces}) = (rho=SI.density, p_ref=SI.of(:p), point=SI.distance)
_patches(p::Symbol) = p
_patches(p) = Tuple(Symbol.(p))

dependencies(::Forces) = (∇U=grad(:U),)
setup(m::Forces, (; region, ∇U)) = force_fields(region, ∇U; m.rho, m.p_ref, m.point)
function row(m::Bound{<:Forces})
    (; pressure, viscous, moment) = _forces(m, m.region, m.params.patch)
    (Fpx=pressure[1], Fpy=pressure[2], Fpz=pressure[3], Fvx=viscous[1], Fvy=viscous[2], Fvz=viscous[3],
        Mx=moment[1], My=moment[2], Mz=moment[3])
end
row_units(::Bound{<:Forces}) = (Fpx=SI.force, Fpy=SI.force, Fpz=SI.force, Fvx=SI.force, Fvy=SI.force, Fvz=SI.force,
    Mx=SI.force*SI.distance, My=SI.force*SI.distance, Mz=SI.force*SI.distance)

"""
    forces(sim, patch; rho=nothing, p_ref=0, point=[0, 0, 0], units=false)

The force on `patch` (or a tuple of patches; `:fluid => :wall` with several regions) now, as [`Forces`](@ref) computes it: a `NamedTuple` with
`pressure`, `viscous`, `moment` (about `point`), `patch` and `time`, in SI; the forces and moment as quantities
with `units=true` (`using Unitful`). Collective on a distributed mesh.
"""
function forces(sim, patch; rho=nothing, p_ref=0.0, point=SVector(0.0, 0.0, 0.0), units::Bool=false)
    region, p = of_region(has_patch, sim, patch)
    p = _patches(p)
    rho, p_ref, point = to_si(rho, SI.density, "`rho`"), to_si(p_ref, field_units(region, :p), "`p_ref`"),
        to_si(point, SI.distance, "`point`")
    F = _forces(force_fields(region, velocity_gradient(region); rho, p_ref, point), region, p)
    q(x, d) = units ? with_units(x, d) : x
    (; patch=p, time=region.clock.time, pressure=q(F.pressure, SI.force), viscous=q(F.viscous, SI.force),
        moment=q(F.moment, SI.force*SI.distance))
end

# whether momentum is per unit density, so that pressure, stress and flux are too: ρ then scales them
is_kinematic(region) = isnothing(momentum_density(params(region.models.flow)))

# the gradient of the velocity now, whatever the algorithm keeps
velocity_gradient(region) = Equations.bound_grad(Bindings(region), grad(region.models.flow.U); shared=false)
# what a fluid exerts on the faces of a patch per area: its pressure, its viscous stress, and their moment about `point`
function force_fields(region, ∇U; rho=nothing, p_ref=0.0, point=(0.0, 0.0, 0.0))
    (; flow, material) = model = region.models
    (; normal, centre) = mesh(region).faces
    kinematic = is_kinematic(region)
    ρ = kinematic && !isnothing(rho) ? rho : material.rhof
    ρp = kinematic ? ρ : 1.0 # absolute pressure is not scaled
    pf, x₀, ν = bind!(region, face(flow.p)), SVector{3}(point), Equations.viscosity_at_faces(model)
    pressure = @field ρp*(pf - p_ref)*normal
    viscous = @field -ρ*$(ViscousTraction(∇U, ν))
    (; ∇U, forces=@field force_and_moment(pressure, viscous, centre - x₀))
end
@inline force_and_moment(p, τ, r) = vcat(p, τ, r × (p + τ))
function _forces((; forces), region, patches)
    F = surface_integral(region, forces, patches)
    (pressure=F[SVector(1, 2, 3)], viscous=F[SVector(4, 5, 6)], moment=F[SVector(7, 8, 9)])
end
_patches_of(p::Symbol) = (p,)
_patches_of(p::Tuple) = p

# NEW SECTION. Averages on patches and volumes

"""
    SurfaceAverage(field, patch; weight=Area(), every=Iterations(1), start=nothing, stop=nothing, name=nothing,
        format=CSV())
    SurfaceIntegral(field, patch; weight=Area(), ...)

Monitors of the mean and the integral of `field` on `patch`, by the face area or, with `weight=MassFlux()`, by
the face flux. `field` is a name, whose boundary values its conditions give, or a formula of names: `@field(:p + :rho*(:U⋅:U)/2)`. Columns `mean` or
`integral` (scalar), or `x`, `y`, `z`. Series `postProcessing/surfaceaverage_<field>_<patch>.csv`; [`surface_average`](@ref) and
[`surface_integral`](@ref) give the same values.
"""
struct SurfaceAverage{F,W} <: AbstractMonitor
    field::F
    patch::Symbol
    weight::W
end
struct SurfaceIntegral{F,W} <: AbstractMonitor
    field::F
    patch::Symbol
    weight::W
end
const OnSurface = Union{SurfaceAverage,SurfaceIntegral}
SurfaceAverage(field, patch::Symbol; weight=Area(), schedule...) = Recorded(SurfaceAverage(_by_name(:SurfaceAverage, field), patch, weight); schedule...)
SurfaceIntegral(field, patch::Symbol; weight=Area(), schedule...) = Recorded(SurfaceIntegral(_by_name(:SurfaceIntegral, field), patch, weight); schedule...)
@doc (@doc SurfaceAverage) SurfaceIntegral

dependencies(m::OnSurface) = (φf=face(m.field),)
row(m::Bound{<:SurfaceAverage}) = _named(surface_average(m.region, m.φf, m.params.patch; m.params.weight))
row(m::Bound{<:SurfaceIntegral}) = _named(surface_integral(m.region, m.φf, m.params.patch; m.params.weight), :integral)
row_units(m::Bound{<:SurfaceAverage}) = map(_ -> units_of(m.region, m.params.field), _named(value_like(m.φf)))
row_units(m::Bound{<:SurfaceIntegral}) = map(_ -> _times(units_of(m.region, m.params.field), m.params.weight isa Area ? SI.distance^2 : _flow_units(m.region)),
    _named(value_like(m.φf), :integral))
_times(::Nothing, u) = nothing
_times(a, b) = a*b

_named(x::Number, name=:mean) = NamedTuple{(name,)}((x,))
_named(x::StaticVector{3}, name=:mean) = (x=x[1], y=x[2], z=x[3])
# the units of a field by its name; a formula states none
units_of(region, name::Symbol) = field_units(region, name)
units_of(region, formula) = nothing

# those of a simulation, in the region that has the fields and patches named
for f ∈ (:volume_integral, :volume_average)
    @eval Calculate.$f(sim::Simulation, φ; kw...) = ((region, φ) = of_region(has_field, sim, φ); $f(region, φ; kw...))
end
for f ∈ (:surface_integral, :surface_average)
    @eval Calculate.$f(sim::Simulation, φ, patch; kw...) =
        ((region, p) = of_region((r, x) -> has_patch(r, x) && has_field(r, φ), sim, patch); $f(region, φ, _patches(p); kw...))
end

"""
    HeatFlow(patch; every=Iterations(1), start=nothing, stop=nothing, name=nothing, format=CSV())

Monitor of the heat conducted out of the region through `patch`, `∫ -κ ∂T/∂n dA`, in W: the diffusive flux of its energy equation, which that
equation balances. Column `Q`; series `postProcessing/heatflow_<patch>.csv`.
"""
struct HeatFlow <: AbstractMonitor
    patch::Symbol
end
watches(m::HeatFlow, r) = has_field(r.region, :T) && has_patch(r.region, m.patch)
function setup(::HeatFlow, (; region))
    unknown = region.fields[first(face_source(region.models, :T))]
    i = findfirst(e -> hasproperty(e, :unknown) && e.unknown === unknown, region.equations)
    F = Calculate.face_work(region, region.fields.T)
    (; F, scale=ModelPhysics.heat_scale(region.models), flux=@field(F/$(mesh(region).faces.area)), equation=isnothing(i) ? nothing : region.equations[i],
        ∂T∂n=NormalGradient(bind!(region, face(region.fields.T))))
end
function row((; region, params, F, scale, flux, equation, ∂T∂n)::Bound{HeatFlow})
    diffusive_flux!(F, equation, region, ∂T∂n)
    (Q=scale*surface_integral(region, flux, params.patch),)
end
diffusive_flux!(F, e, region, ∂T∂n) = Equations.diffusive_flux!(F, e)
# a flow whose energy is part of a state (`Godunov`)
diffusive_flux!(F, ::Nothing, region, ∂T∂n) = (interpolate!(bind!(region, face(region.fields.T))); @. F = -region.models.energy.kappaf*∂T∂n)
row_units(::Bound{HeatFlow}) = (Q=SI.power,)

# NEW SECTION. Values on one patch

"""
    PatchField(region, patch, φ)

The values of `φ` on the faces of `patch` (a field, formula or name as [`surface_integral`](@ref) takes them), with the patch name,
its face range in the mesh of this rank and the time: `values` is an array on the device of the region.
On a distributed mesh each rank holds its own faces.
"""
struct PatchField{V,R,T}
    patch::Symbol
    faces::R
    time::T
    values::V
end
function PatchField(region::Region, patch::Symbol, φ)
    φ, faces = on_faces(region, φ), patch_faces(region, patch)
    boundary_values!(φ, patch)
    PatchField(patch, faces, region.clock.time, patch_values(f -> φ[f], faces, mesh(region).faces.area))
end
Fields.location(pf::PatchField) = AtPatch(pf.patch)
Base.show(io::IO, pf::PatchField) = print(io, "PatchField(:", pf.patch, ", ", length(pf.faces), " faces, time=", pf.time, ")")

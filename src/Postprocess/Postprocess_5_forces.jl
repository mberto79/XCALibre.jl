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

@maths function measure((; patch, rho, p_ref, point, centre, self)::Forces)
    fₚ, fᵥ = surface_forces(self, rho, p_ref)
    r = centre - $(SVector{3}(point))
    (Fp=surface_integral(fₚ, patch), Fv=surface_integral(fᵥ, patch), M=surface_integral(r × (fₚ + fᵥ), patch))
end
measure_units(::Bound{<:Forces}) = (Fp=SI.force, Fv=SI.force, M=SI.force*SI.distance)

# what a fluid exerts on the faces of a patch per area: its pressure over `p_ref` and its viscous stress; a flow of constant density has both over its density
@maths function surface_forces((; U, p, nu, nut, normal, self)::AbstractMonitor, given, p_ref)
    ρ = density_of(self, given)
    fₚ = is_kinematic(self.region) ? ρ*(p - p_ref)*normal : (p - p_ref)*normal
    fₚ, -traction(ViscousStress(ρ*(nu + nut), U))
end
density_of((; region), given) = is_kinematic(region) && !isnothing(given) ? given : region.models.material.rho
# whether momentum is per unit density, so that pressure, stress and flux are too: ρ then scales them
is_kinematic(region) = isnothing(momentum_density(params(region.models.flow)))

"""
    forces(sim, patch; rho=nothing, p_ref=0, point=[0, 0, 0], units=false)

The force on `patch` (or a tuple of patches; `:fluid => :wall` with several regions) now, as [`Forces`](@ref) computes it: a `NamedTuple` with
`pressure`, `viscous`, `moment` (about `point`), `patch` and `time`, in SI; the forces and moment as quantities
with `units=true` (`using Unitful`). Collective on a distributed mesh.
"""
function forces(sim, patch; rho=nothing, p_ref=0.0, point=SVector(0.0, 0.0, 0.0), units::Bool=false)
    region, p = of_region(has_patch, sim, patch)
    p = _patches(p)
    F = measure(region, Forces(p; rho, p_ref, point))
    q(x, d) = units ? with_units(x, d) : x
    (; patch=p, time=region.clock.time, pressure=q(F.Fp, SI.force), viscous=q(F.Fv, SI.force), moment=q(F.M, SI.force*SI.distance))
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

@maths measure((; field, patch, weight)::SurfaceAverage) = _named(surface_average(quantity(field), patch; weight))
@maths measure((; field, patch, weight)::SurfaceIntegral) = _named(surface_integral(quantity(field), patch; weight), :integral)
measure_units((; region, params)::Bound{<:SurfaceAverage}) = map(_ -> units_of(region, params.field), _named(_like(region, params.field)))
measure_units((; region, params)::Bound{<:SurfaceIntegral}) =
    map(_ -> _times(units_of(region, params.field), params.weight isa Area ? SI.distance^2 : _flow_units(region)), _named(_like(region, params.field), :integral))
_like(region, field) = zero(value_like(Maths.quantity_of(region, field)))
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
@maths function measure((; T, patch, area, self)::HeatFlow)
    ϕ = diffusive_flux(T) # nothing where the energy is part of a state (`Godunov`)
    q = isnothing(ϕ) ? -$(self.region.models.energy.kappaf)*normal_gradient(T) : $(ModelPhysics.heat_scale(self.region.models))*ϕ/area
    (; Q=surface_integral(q, patch))
end
measure_units(::Bound{HeatFlow}) = (Q=SI.power,)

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
    PatchField(patch, faces, region.clock.time, patch_values(f -> φ[f], faces, mesh(region).faces.area))
end
Fields.location(pf::PatchField) = AtPatch(pf.patch)
Base.show(io::IO, pf::PatchField) = print(io, "PatchField(:", pf.patch, ", ", length(pf.faces), " faces, time=", pf.time, ")")

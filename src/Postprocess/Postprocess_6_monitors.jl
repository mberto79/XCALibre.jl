export ForceCoefficients, YPlus, FlowRate, MassBalance, FieldMinMax, VolumeAverage, VolumeIntegral, MomentumFlux

# NEW SECTION. Force coefficients

"""
    ForceCoefficients(patch; Uref, Aref, lref=1, rho=nothing, p_ref=0, point=[0, 0, 0], drag=[1, 0, 0],
        lift=[0, 1, 0], every=Iterations(1), start=nothing, stop=nothing, name=nothing, format=CSV())

Monitor of `Cd`, `Cl` and `Cm` of `patch` (or a tuple of patches): the force of [`Forces`](@ref) along `drag`
and `lift` over `q = ½ ρ Uref² Aref`, and its moment about `point` around `drag × lift` over `q lref`.
`rho` is the reference density, by default the fluid's in an incompressible run (give it in a compressible
one). Series `postProcessing/coefficients_<patch>.csv`.
"""
struct ForceCoefficients{F,U,A,L,D} <: AbstractMonitor
    forces::F
    Uref::U
    Aref::A
    lref::L
    drag::D
    lift::D
end
ForceCoefficients(patch::PatchNames; Uref, Aref, lref=InSI(1.0), rho=nothing, p_ref=0.0, point=SVector(0.0, 0.0, 0.0),
    drag=SVector(1.0, 0.0, 0.0), lift=SVector(0.0, 1.0, 0.0), schedule...) = Recorded(ForceCoefficients(
        Forces(_patches(patch), rho, p_ref, Tuple(point)), Uref, Aref, lref, SVector{3,Float64}(drag...), SVector{3,Float64}(lift...)); schedule...)
units(::Type{<:ForceCoefficients}) = (Uref=SI.velocity, Aref=SI.distance^2, lref=SI.distance)

monitor_name(m::ForceCoefficients) = "coefficients_" * join(_patches_of(m.forces.patch), '_')
watches(m::ForceCoefficients, r) = watches(m.forces, r)
@maths function measure((; forces, Uref, Aref, lref, drag, lift, centre, self)::ForceCoefficients)
    (; patch, rho, p_ref, point) = forces
    fₚ, fᵥ = surface_forces(self, rho, p_ref)
    F, r = surface_integral(fₚ + fᵥ, patch), centre - $(SVector{3}(point))
    q = $(reference_density(self.region, rho)*Uref^2*Aref/2)
    (Cd=$((F ⋅ drag)/q), Cl=$((F ⋅ lift)/q), Cm=surface_integral((r × (fₚ + fᵥ)) ⋅ $(drag × lift), patch)/(q*lref))
end
reference_density(region, given) = something(given, is_kinematic(region) ? Float64(region.models.material.rho[1]) :
    throw(ArgumentError("ForceCoefficients: give rho, the reference density, in a flow of variable density")))
measure_units(::Bound{<:ForceCoefficients}) = (Cd=SI.dimensionless, Cl=SI.dimensionless, Cm=SI.dimensionless)

# NEW SECTION. Wall and cell numbers

"""
    YPlus(patch; every=Iterations(1), start=nothing, stop=nothing, name=nothing, format=CSV())

Monitor of the minimum, area-weighted mean and maximum `y⁺ = δ u_τ / ν` on the wall `patch`: `δ` the distance
from the wall face to its cell centre, `u_τ = √|τ_w|` from the tangential part of the viscous stress of
[`wall_shear_stress`](@ref). Columns `min`, `mean`, `max`; series `postProcessing/yplus_<patch>.csv`. The values of
its last row on the patch are written with the results as the wall field `yplus` (OpenFOAM: patch values of one
`yplus` field for every `YPlus` patch; VTK: `<results>_yplus_<patch>.vtp`).
"""
struct YPlus <: AbstractMonitor
    patch::Symbol
end
@maths function measure((; patch, U, nu, nut, normal, delta, self)::YPlus)
    τ = traction(ViscousStress(nu + nut, U)) # over the density
    y⁺ = delta*sqrt(norm(tangential(τ, normal)))/nu
    keep_patch!(self, patch, y⁺)
    (min=minimum(y⁺, patch), mean=surface_average(y⁺, patch), max=maximum(y⁺, patch))
end
measure_units(::Bound{YPlus}) = (min=SI.dimensionless, mean=SI.dimensionless, max=SI.dimensionless)
keep_patch!(self, patch, y⁺) = self.cache[:yplus] = PatchField(self.region, patch, y⁺)
outputs(m::Bound{YPlus}) = haskey(m.cache, :yplus) ? (:yplus => m.cache[:yplus],) : ()

# NEW SECTION. Flow through patches

"""
    FlowRate(patch; every=Iterations(1), start=nothing, stop=nothing, name=nothing, format=CSV())

Monitor of the flow out through `patch`, the sum of the face flux of the flow algorithm (of mass, or of volume in a
flow of constant density; negative inwards). Column `flow`; series
`postProcessing/flowrate_<patch>.csv`.
"""
struct FlowRate <: AbstractMonitor
    patch::Symbol
end
@maths measure((; patch)::FlowRate) = (; flow=surface_integral(1, patch; weight=MassFlux()))
measure_units(m::Bound{FlowRate}) = (flow=_flow_units(m.region),)
_flow_units(region) = mass_flux_units(params(region.models.flow), region)

"""
    MassBalance(; every=Iterations(1), start=nothing, stop=nothing, name=nothing, format=CSV())

Monitor of the flow out through every patch (as [`FlowRate`](@ref)), one column per patch, and their sum,
`total`: a case that adds or removes mass outside the mesh checks its own balance. Series
`postProcessing/massbalance.csv`.
"""
struct MassBalance <: AbstractMonitor end
function measure((; region)::Bound{MassBalance})
    patches = _all_patches(region)
    flows = map(p -> surface_integral(region, 1, p; weight=MassFlux()), patches)
    NamedTuple{(patches..., :total)}((flows..., sum(flows)))
end
_all_patches(region) = Tuple(b.name for b ∈ get_boundaries(mesh(region).boundaries))
measure_units((; region)::Bound{MassBalance}) = (names = (_all_patches(region)..., :total); NamedTuple{names}(map(_ -> _flow_units(region), names)))

"""
    MomentumFlux(patch; p_ref=0, rho=nothing, every=Iterations(1), start=nothing, stop=nothing, name=nothing,
        format=CSV())

Monitor of the stream thrust through `patch`, `Σ ṁ_f U_f + (p_f - p_ref) n_f A_f` with the boundary values
of `U` and `p`; with [`Forces`](@ref), the control-volume thrust. In an incompressible run the flux and
pressure are kinematic and are scaled by `rho` (default the fluid's). Columns `x`, `y`, `z`; series
`postProcessing/momentumflux_<patch>.csv`.
"""
struct MomentumFlux{T,R} <: AbstractMonitor
    patch::Symbol
    p_ref::T
    rho::R
end
MomentumFlux(patch::Symbol; p_ref=0.0, rho=nothing, schedule...) = Recorded(MomentumFlux(patch, p_ref, rho); schedule...)
units(::Type{<:MomentumFlux}) = (p_ref=SI.of(:p), rho=SI.density)
# ∫ U dṁ + ∫ (p - p_ref) n dA
@maths function measure((; U, p, patch, p_ref, rho, normal, self)::MomentumFlux)
    ρ = is_kinematic(self.region) ? $(something(self.params.rho, Float64(self.region.models.material.rho[1]))) : 1.0
    F = ρ*(surface_integral(U, patch; weight=MassFlux()) + surface_integral((p - p_ref)*normal, patch))
    (x=F[1], y=F[2], z=F[3])
end
measure_units(::Bound{<:MomentumFlux}) = (x=SI.force, y=SI.force, z=SI.force)

# NEW SECTION. Field extremes and averages

"""
    FieldMinMax(fields...; every=Iterations(1), start=nothing, stop=nothing, name=nothing, format=CSV())

Monitor of the minimum and maximum over the cells of each field named (the magnitude of a vector field), or of one formula of names,
`FieldMinMax(@field(norm(:U)/sqrt(1.4*287*:T)); name="mach")`.
Columns `<field>_min`, `<field>_max` (`min`, `max` of a formula); series `postProcessing/fieldminmax_<fields>.csv`.
"""
struct FieldMinMax{F<:Tuple} <: AbstractMonitor
    field::F
end
"""
    VolumeAverage(fields...; group=nothing, every=Iterations(1), start=nothing, stop=nothing, name=nothing, format=CSV())
    VolumeIntegral(fields...; group=nothing, ...)

Monitors of the volume-weighted mean and the volume integral of each field named, or of one formula of names (`@field(2*:nu*magsqr(symm(grad(:U))))`), over the region or its cells of
`group`, as [`volume_average`](@ref) and [`volume_integral`](@ref). Columns `<field>` (`<field>_x`, `_y`, `_z` of a vector field; `mean` or `integral`
of a formula); series `postProcessing/volumeaverage_<fields>.csv`.
"""
struct VolumeAverage{F<:Tuple,G} <: AbstractMonitor
    field::F
    group::G
end
struct VolumeIntegral{F<:Tuple,G} <: AbstractMonitor
    field::F
    group::G
end
@doc (@doc VolumeAverage) VolumeIntegral
const OfCells = Union{FieldMinMax,VolumeAverage,VolumeIntegral}
FieldMinMax(fields::Union{Symbol,Pointwise}...; schedule...) = Recorded(FieldMinMax(_each_or_one(fields)); schedule...)
VolumeAverage(fields::Union{Symbol,Pointwise}...; group=nothing, schedule...) = Recorded(VolumeAverage(_each_or_one(fields), group); schedule...)
VolumeIntegral(fields::Union{Symbol,Pointwise}...; group=nothing, schedule...) = Recorded(VolumeIntegral(_each_or_one(fields), group); schedule...)
_each_or_one(fields) = all(f -> f isa Symbol, fields) || length(fields) == 1 ? fields :
    throw(ArgumentError("a monitor takes names, or one formula: give each formula a monitor of its own"))

@maths measure((; field, self)::FieldMinMax) = $(_columns(name -> extremes(self, name), field))
@maths measure((; field, self)::Union{VolumeAverage,VolumeIntegral}) = $(_columns(name -> over_the_volume(self, name), field))
@maths over_the_volume((; group)::VolumeAverage, name) = _parts(name, volume_average(quantity(name); group), :mean)
@maths over_the_volume((; group)::VolumeIntegral, name) = _parts(name, volume_integral(quantity(name); group), :integral)
@maths function extremes((; self)::FieldMinMax, name)
    φ = quantity(name)
    a = value_like(φ) isa Number ? φ : norm(φ)
    _label(name, (min=minimum(a), max=maximum(a)))
end
measure_units((; region, params)::Bound{<:FieldMinMax}) = _columns(name -> (u = units_of(region, name); _label(name, (min=u, max=u))), params.field)
measure_units((; region, params)::Bound{<:VolumeAverage}) = _columns(name -> map(_ -> units_of(region, name), _parts(name, _like(region, name), :mean)), params.field)
measure_units((; region, params)::Bound{<:VolumeIntegral}) = _columns(name -> map(_ -> _times(units_of(region, name), SI.distance^3), _parts(name, _like(region, name), :integral)), params.field)
_columns(f, names) = merge(map(f, names)...)
_label(name::Symbol, x::NamedTuple) = NamedTuple{map(n -> Symbol(name, :_, n), keys(x))}(values(x))
_label(formula, x::NamedTuple) = x
_parts(name::Symbol, x::Number, kind) = NamedTuple{(name,)}((x,))
_parts(name::Symbol, x::StaticVector{3}, kind) = _label(name, (x=x[1], y=x[2], z=x[3]))
_parts(formula, x, kind) = _named(x, kind)

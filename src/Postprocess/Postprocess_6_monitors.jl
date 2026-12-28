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
dependencies(m::ForceCoefficients) = dependencies(m.forces)
function setup(m::ForceCoefficients, state)
    region = state.region
    rho_ref = something(m.forces.rho, is_kinematic(region) ? Float64(region.models.material.rho[1]) :
        throw(ArgumentError("ForceCoefficients: give rho, the reference density, in a flow of variable density")))
    (; setup(m.forces, state)..., rho_ref)
end
function row(b::Bound{<:ForceCoefficients})
    (; forces, Uref, Aref, lref, drag, lift) = b.params
    (; pressure, viscous, moment) = _forces(b, b.region, forces.patch)
    q = b.rho_ref*Uref^2*Aref/2
    F = pressure + viscous
    (Cd=(F ⋅ drag)/q, Cl=(F ⋅ lift)/q, Cm=(moment ⋅ (drag × lift))/(q*lref))
end
row_units(::Bound{<:ForceCoefficients}) = (Cd=SI.dimensionless, Cl=SI.dimensionless, Cm=SI.dimensionless)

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
dependencies(::YPlus) = (∇U=grad(:U),)
function setup(::YPlus, (; region, ∇U))
    (; normal, delta) = mesh(region).faces
    (; material) = model = region.models
    τ = ViscousTraction(∇U, Equations.viscosity_at_faces(model)) # over the density
    (; ∇U, yplus=@field(delta*sqrt(norm(tangential(τ, normal)))/material.nuf), last=Ref{Union{Nothing,PatchField}}(nothing))
end
outputs(m::Bound{YPlus}) = m.last[] === nothing ? () : (:yplus => m.last[],)
function row((; region, params, ∇U, yplus, last)::Bound{YPlus})
    refresh!(∇U)
    (; patch) = params
    last[] = PatchField(region, patch, yplus)
    (min=minimum(region, yplus, patch), mean=surface_average(region, yplus, patch), max=maximum(region, yplus, patch))
end
row_units(::Bound{YPlus}) = (min=SI.dimensionless, mean=SI.dimensionless, max=SI.dimensionless)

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
row(m::Bound{FlowRate}) = (flow=_flow(m.region, m.params.patch),)
row_units(m::Bound{FlowRate}) = (flow=_flow_units(m.region),)
_flow(region, patch) = surface_integral(region, 1, patch; weight=MassFlux())
_flow_units(region) = mass_flux_units(params(region.models.flow), region)

"""
    MassBalance(; every=Iterations(1), start=nothing, stop=nothing, name=nothing, format=CSV())

Monitor of the flow out through every patch (as [`FlowRate`](@ref)), one column per patch, and their sum,
`total`: a case that adds or removes mass outside the mesh checks its own balance. Series
`postProcessing/massbalance.csv`.
"""
struct MassBalance <: AbstractMonitor end
setup(::MassBalance, (; region)) = (patches=Tuple(b.name for b ∈ get_boundaries(mesh(region).boundaries)),)
function row(m::Bound{MassBalance})
    flows = map(p -> _flow(m.region, p), m.patches)
    NamedTuple{(m.patches..., :total)}((flows..., sum(flows)))
end
row_units(m::Bound{MassBalance}) = NamedTuple{(m.patches..., :total)}(map(_ -> _flow_units(m.region), (m.patches..., :total)))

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
dependencies(::MomentumFlux) = (U=face(:U), p=face(:p))
function setup((; p_ref, rho)::MomentumFlux, (; region, U, p))
    (; normal) = mesh(region).faces
    (thrust=@field((p - p_ref)*normal), rho=is_kinematic(region) ? something(rho, Float64(region.models.material.rho[1])) : 1.0)
end
# ∫ U dṁ + ∫ (p - p_ref) n dA
function row((; region, params, U, p, thrust, rho)::Bound{<:MomentumFlux})
    boundary_values!(p, params.patch)
    F = rho*(surface_integral(region, U, params.patch; weight=MassFlux()) + surface_integral(region, thrust, params.patch))
    (x=F[1], y=F[2], z=F[3])
end
row_units(::Bound{<:MomentumFlux}) = (x=SI.force, y=SI.force, z=SI.force)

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

setup(m::OfCells, (; region)) = (φ=map(f -> Equations.named(f, region, m), m.field),)
row((; region, params, φ)::Bound{<:FieldMinMax}) = _columns(params, (a, name) -> (m = _magnitude(a); refresh!(a);
    _label(name, (min=minimum(region, m), max=maximum(region, m)))), φ)
row((; region, params, φ)::Bound{<:VolumeAverage}) = _columns(params, (a, name) -> _parts(name, volume_average(region, a; params.group), :mean), φ)
row((; region, params, φ)::Bound{<:VolumeIntegral}) = _columns(params, (a, name) -> _parts(name, volume_integral(region, a; params.group), :integral), φ)
row_units((; region, params, φ)::Bound{<:FieldMinMax}) = _columns(params, (a, name) -> (u = units_of(region, name); _label(name, (min=u, max=u))), φ)
row_units((; region, params, φ)::Bound{<:VolumeAverage}) =
    _columns(params, (a, name) -> map(_ -> units_of(region, name), _parts(name, value_like(a), :mean)), φ)
row_units((; region, params, φ)::Bound{<:VolumeIntegral}) =
    _columns(params, (a, name) -> map(_ -> _times(units_of(region, name), SI.distance^3), _parts(name, value_like(a), :integral)), φ)
_columns(params, f, φ) = merge(map(f, φ, params.field)...)
_magnitude(φ) = value_like(φ) isa Number ? φ : @field norm(φ)
_label(name::Symbol, x::NamedTuple) = NamedTuple{map(n -> Symbol(name, :_, n), keys(x))}(values(x))
_label(formula, x::NamedTuple) = x
_parts(name::Symbol, x::Number, kind) = NamedTuple{(name,)}((x,))
_parts(name::Symbol, x::StaticVector{3}, kind) = _label(name, (x=x[1], y=x[2], z=x[3]))
_parts(formula, x, kind) = _named(x, kind)

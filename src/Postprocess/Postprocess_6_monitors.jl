export ForceCoefficients, YPlus, FlowRate, MassBalance, FieldMinMax, VolumeAverage, MomentumFlux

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
function setup(m::ForceCoefficients, state)
    region = state.region
    rho_ref = something(m.forces.rho, is_kinematic(region) ? Float64(region.models.material.rho[1]) :
        throw(ArgumentError("ForceCoefficients: give rho, the reference density, in a flow of variable density")))
    (; setup(m.forces, state)..., rho_ref)
end
function row(b::Bound{<:ForceCoefficients})
    (; forces, Uref, Aref, lref, drag, lift) = b.params
    (; pressure, viscous, moment) = _forces(b, b.region, forces.patch, forces.p_ref, forces.point)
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
setup(::YPlus, (; region)) = (; _force_inputs(region, nothing; bound=true)..., last=Ref{Any}(nothing))
outputs(m::Bound{YPlus}) = m.last[] === nothing ? () : (:yplus => m.last[],)
function row(s::Bound{YPlus})
    region, patch = s.region, s.params.patch
    τ = _traction(s, region, patch, _patch_bc(s.bcs, boundary_index(s.boundary_info, patch)))
    τf, i0, nu = τ.values, first(τ.faces) - 1, s.nu
    yplus = PatchField(region, patch, (fID, d) -> (t = τf[fID - i0]; n = d.faces.normal[fID];
        d.faces.delta[fID]*sqrt(norm(tangential(t, n)))/nu[d.owner[fID]]))
    s.last[] = yplus
    (min=_extreme(region, min, yplus.values), mean=surface_average(yplus), max=_extreme(region, max, yplus.values))
end

row_units(::Bound{YPlus}) = (min=SI.dimensionless, mean=SI.dimensionless, max=SI.dimensionless)

# min or max over ranks; a rank without values gives the neutral value
_extreme(region, op, v) = (T = value_type(mesh(region)); allreduce(region, op, reduce(op, v; init=_neutral(op, T))))
_neutral(::typeof(min), T) = typemax(T)
_neutral(::typeof(max), T) = typemin(T)

# NEW SECTION. Flow through patches

"""
    FlowRate(patch; every=Iterations(1), start=nothing, stop=nothing, name=nothing, format=CSV())

Monitor of the flow out through `patch`, the sum of the face flux of the flow algorithm (volume flow in an
incompressible run, mass flow in a compressible one; negative inwards). Column `flow`; series
`postProcessing/flowrate_<patch>.csv`.
"""
struct FlowRate <: AbstractMonitor
    patch::Symbol
end
row(m::Bound{FlowRate}) = (flow=_flow(m.region, m.params.patch),)
row_units(m::Bound{FlowRate}) = (flow=_flow_units(m.region),)
_flow(region, patch) = surface_integral(region, patch, (fID, d) -> one(eltype(d.faces.area)); weight=MassFlux())
_flow_units(region) = field_units(region, conserved_flux(params(region.models.flow)))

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
setup(m::MomentumFlux, (; region)) = (U=_boundary_values(region, :U), p=_boundary_values(region, :p), flux=_corrected_flux(params(region.models.flow), region),
    rho=is_kinematic(region) ? something(m.rho, Float64(region.models.material.rho[1])) : 1.0)
# the flux after the pressure corrected it: `mdotf` of a mixture is that of the α transport, made before
_corrected_flux(flow, region) = lookup(region, conserved_flux(flow))
_corrected_flux(::AbstractMultiphase, region) = Pointwise(*, lookup(region, :rhof), lookup(region, :phif))
function row(m::Bound{<:MomentumFlux})
    region = m.region
    foreach(φf -> boundary_values!(φf, patch_faces(region, m.params.patch)), (m.U, m.p))
    Uf, pf, flux = m.U.result, m.p.result, m.flux
    TF = float_type(mesh(region))
    p_ref, rho = TF(m.params.p_ref), TF(m.rho)
    (; faces) = mesh(region)
    F = rho*allreduce_sum(region, patch_sum(patch_faces(region, m.params.patch), faces.area) do fID
        flux[fID]*Uf[fID] + (pf[fID] - p_ref)*faces.area[fID]*faces.normal[fID]
    end)
    (x=F[1], y=F[2], z=F[3])
end
row_units(::Bound{<:MomentumFlux}) = (x=SI.force, y=SI.force, z=SI.force)

# NEW SECTION. Field extremes and averages

"""
    FieldMinMax(fields...; every=Iterations(1), start=nothing, stop=nothing, name=nothing, format=CSV())

Monitor of the minimum and maximum over the cells of each field named (the magnitude of a vector field).
Columns `<field>_min`, `<field>_max`; series `postProcessing/fieldminmax_<fields>.csv`.
"""
struct FieldMinMax{F<:Tuple} <: AbstractMonitor
    field::F
end
FieldMinMax(fields::Symbol...; schedule...) = Recorded(FieldMinMax(fields); schedule...)
function row(m::Bound{<:FieldMinMax})
    region, names = m.region, m.params.field
    msh = mesh(region)
    vals = map(names) do name
        v = _magnitudes(_cell_values(msh, _region_field(region, name))...)
        (_extreme(region, min, v), _extreme(region, max, v))
    end
    NamedTuple{_min_max(names)}(Tuple(x for v ∈ vals for x ∈ v))
end
row_units(m::Bound{<:FieldMinMax}) = NamedTuple{_min_max(m.params.field)}(Tuple(field_units(m.region, n) for n ∈ m.params.field for _ ∈ 1:2))
_min_max(names) = Tuple(Symbol(n, s) for n ∈ names for s ∈ (:_min, :_max))
_cell_values(mesh, φ) = map(a -> owned(mesh, a), arrays(φ))
_cell_values(mesh, φ::ConstantScalar) = ((φ[1],),)
_magnitudes(a) = a
_magnitudes(a...) = Broadcast.instantiate(Broadcast.broadcasted((x...) -> norm(SVector(x)), a...)) # a lazy reduction, nothing allocated

"""
    VolumeAverage(fields...; every=Iterations(1), start=nothing, stop=nothing, name=nothing, format=CSV())

Monitor of the volume-weighted mean of each field named, as [`volume_average`](@ref). Columns `<field>`,
or `<field>_x`, `_y`, `_z` for a vector field; series `postProcessing/volumeaverage_<fields>.csv`.
"""
struct VolumeAverage{F<:Tuple} <: AbstractMonitor
    field::F
end
VolumeAverage(fields::Symbol...; schedule...) = Recorded(VolumeAverage(fields); schedule...)
row(m::Bound{<:VolumeAverage}) = merge(map(n -> _averaged(n, volume_average(m.region, n)), m.params.field)...)
row_units(m::Bound{<:VolumeAverage}) = merge(map(n -> _units_of(m.region, n, x -> _averaged(n, x)), m.params.field)...)
_averaged(n, x::Number) = NamedTuple{(n,)}((x,))
_averaged(n, x::AbstractVector) = NamedTuple{(Symbol(n, :_x), Symbol(n, :_y), Symbol(n, :_z))}(Tuple(x))

export ForceCoefficients, YPlus, Courant, FlowRate, MassBalance, FieldMinMax, VolumeAverage, MomentumFlux

# NEW SECTION. Force coefficients

"""
    ForceCoefficients(patch; Uref, Aref, lref=1, rho=nothing, p_ref=0, point=[0, 0, 0], drag=[1, 0, 0],
        lift=[0, 1, 0], every=Iterations(1), start=nothing, stop=nothing, name=nothing, format=CSV())

Monitor of `Cd`, `Cl` and `Cm` of `patch` (or a tuple of patches): the force of [`Forces`](@ref) along `drag`
and `lift` over `q = ½ ρ Uref² Aref`, and its moment about `point` around `drag × lift` over `q lref`.
`rho` is the reference density, by default the fluid's in an incompressible run (give it in a compressible
one). Series `postProcessing/coefficients_<patch>.csv`.
"""
struct ForceCoefficients{F,U,A,L,R,D,E,S,B,O} <: AbstractMonitor
    forces::F
    Uref::U
    Aref::A
    lref::L
    rho::R
    drag::D
    lift::D
    every::E
    start::S
    stop::B
    name::String
    format::O
end
function ForceCoefficients(patch; Uref, Aref, lref=InSI(1.0), rho=nothing, p_ref=0.0, point=SVector(0.0, 0.0, 0.0),
        drag=SVector(1.0, 0.0, 0.0), lift=SVector(0.0, 1.0, 0.0), every=Iterations(1), start=nothing, stop=nothing,
        name=nothing, format=CSV())
    f = Forces(patch; rho, p_ref, point)
    n = something(name, "coefficients_" * join(_patches_of(f.patch), '_'))
    ForceCoefficients(f, Uref, Aref, lref, nothing, SVector{3,Float64}(drag...), SVector{3,Float64}(lift...), every, start, stop, String(n), format)
end

units(::Type{<:ForceCoefficients}) = (Uref=SI.velocity, Aref=SI.distance^2, lref=SI.distance)

function setup(m::ForceCoefficients, region)
    rho = something(m.forces.rho, params(region.models.flow) isa AbstractIncompressible ? Float64(region.models.material.rho[1]) :
        throw(ArgumentError("ForceCoefficients: give rho, the reference density, in a compressible run")))
    ForceCoefficients(setup(m.forces, region), m.Uref, m.Aref, m.lref, rho, m.drag, m.lift, m.every, m.start, m.stop,
        m.name, m.format)
end
update!(::ForceCoefficients, region) = nothing
function row(m::ForceCoefficients, region)
    f = m.forces
    (; pressure, viscous, moment) = _forces(f.state, region, f.patch, f.p_ref, f.point)
    q = m.rho*m.Uref^2*m.Aref/2
    F = pressure + viscous
    (Cd=(F ⋅ m.drag)/q, Cl=(F ⋅ m.lift)/q, Cm=(moment ⋅ (m.drag × m.lift))/(q*m.lref))
end
row_units(::ForceCoefficients, region) = (Cd=SI.dimensionless, Cl=SI.dimensionless, Cm=SI.dimensionless)

# NEW SECTION. Wall and cell numbers

"""
    YPlus(patch; every=Iterations(1), start=nothing, stop=nothing, name=nothing, format=CSV())

Monitor of the minimum, area-weighted mean and maximum `y⁺ = δ u_τ / ν` on the wall `patch`: `δ` the distance
from the wall face to its cell centre, `u_τ = √|τ_w|` from the tangential part of the viscous stress of
[`wall_shear_stress`](@ref). Columns `min`, `mean`, `max`; series `postProcessing/yplus_<patch>.csv`. The values of
its last row on the patch are written with the results as the wall field `yplus` (OpenFOAM: patch values of one
`yplus` field for every `YPlus` patch; VTK: `<results>_yplus_<patch>.vtp`).
"""
struct YPlus{E,S,B,N,O,W} <: AbstractMonitor
    patch::Symbol
    every::E
    start::S
    stop::B
    name::N
    format::O
    state::W
end
YPlus(patch::Symbol; every=Iterations(1), start=nothing, stop=nothing, name=nothing, format=CSV()) =
    YPlus(patch, every, start, stop, name, format, nothing)
setup(m::YPlus, region) = YPlus(m.patch, m.every, m.start, m.stop, m.name, m.format,
    (; _force_inputs(region, nothing; bound=true)..., last=Ref{Any}(nothing)))
update!(::YPlus, region) = nothing
outputs(m::YPlus) = m.state.last[] === nothing ? () : (:yplus => m.state.last[],)
function row(m::YPlus, region)
    s = m.state
    τ = _traction(s, region, m.patch, _patch_bc(s.bcs, boundary_index(s.boundary_info, m.patch)))
    τf, i0, nu = τ.values, first(τ.faces) - 1, s.nu
    yplus = PatchField(region, m.patch, (fID, d) -> (t = τf[fID - i0]; n = d.faces.normal[fID];
        d.faces.delta[fID]*sqrt(norm(tangential(t, n)))/nu[d.owner[fID]]))
    s.last[] = yplus
    (min=_extreme(region, min, yplus.values), mean=surface_average(yplus), max=_extreme(region, max, yplus.values))
end

row_units(::YPlus, region) = (min=SI.dimensionless, mean=SI.dimensionless, max=SI.dimensionless)

# min or max over ranks; a rank without values gives the neutral value
_extreme(region, op, v) = allreduce(region, op, isempty(v) ? _neutral(op, eltype(v)) : reduce(op, v))
_neutral(::typeof(min), T) = typemax(T)
_neutral(::typeof(max), T) = typemin(T)

"""
    Courant(; every=Iterations(1), start=nothing, stop=nothing, name=nothing, format=CSV())

Monitor of the maximum and volume-weighted mean cell Courant number `|U| Δt / Δx`, with `Δx = V^(1/d)` (the
convective criterion of `Adaptive` time steps). Columns `max`, `mean`; series `postProcessing/courant.csv`.
"""
struct Courant{E,S,B,N,O} <: AbstractMonitor
    every::E
    start::S
    stop::B
    name::N
    format::O
end
Courant(; every=Iterations(1), start=nothing, stop=nothing, name=nothing, format=CSV()) = Courant(every, start, stop, name, format)
update!(::Courant, region) = nothing
function row(::Courant, region)
    m = mesh(region)
    U, cells, dt = _region_field(region, :U), m.cells, region.clock.dt
    d = _mesh_dim(m)
    range = 1:n_owned_cells(m)
    Co = patch_values(c -> norm(U[c])*dt/_cell_length(cells[c].volume, d), range, m.faces.area)
    V = allreduce_sum(region, patch_sum(c -> cells[c].volume, range, m.faces.area))
    (max=_extreme(region, max, Co), mean=allreduce_sum(region, patch_sum(c -> Co[c]*cells[c].volume, range, Co))/V)
end

row_units(::Courant, region) = (max=SI.dimensionless, mean=SI.dimensionless)

_cell_length(V, d) = d == 2 ? sqrt(V) : V^(one(V)/3)

# NEW SECTION. Flow through patches

"""
    FlowRate(patch; every=Iterations(1), start=nothing, stop=nothing, name=nothing, format=CSV())

Monitor of the flow out through `patch`, the sum of the face flux of the flow algorithm (volume flow in an
incompressible run, mass flow in a compressible one; negative inwards). Column `flow`; series
`postProcessing/flowrate_<patch>.csv`.
"""
struct FlowRate{E,S,B,N,O} <: AbstractMonitor
    patch::Symbol
    every::E
    start::S
    stop::B
    name::N
    format::O
end
FlowRate(patch::Symbol; every=Iterations(1), start=nothing, stop=nothing, name=nothing, format=CSV()) =
    FlowRate(patch, every, start, stop, name, format)
update!(::FlowRate, region) = nothing
row(m::FlowRate, region) = (flow=_flow(region, m.patch),)
row_units(::FlowRate, region) = (flow=field_units(region, :mdotf),)
_flow(region, patch) = surface_integral(region, patch, (fID, d) -> one(eltype(d.faces.area)); weight=MassFlux())

"""
    MassBalance(; every=Iterations(1), start=nothing, stop=nothing, name=nothing, format=CSV())

Monitor of the flow out through every patch (as [`FlowRate`](@ref)), one column per patch, and their sum,
`total`: a case that adds or removes mass outside the mesh checks its own balance. Series
`postProcessing/massbalance.csv`.
"""
struct MassBalance{P,E,S,B,N,O} <: AbstractMonitor
    patches::P
    every::E
    start::S
    stop::B
    name::N
    format::O
end
MassBalance(; every=Iterations(1), start=nothing, stop=nothing, name=nothing, format=CSV()) =
    MassBalance(nothing, every, start, stop, name, format)
setup(m::MassBalance, region) = MassBalance(Tuple(b.name for b ∈ get_boundaries(mesh(region).boundaries)),
    m.every, m.start, m.stop, m.name, m.format)
update!(::MassBalance, region) = nothing
function row(m::MassBalance, region)
    flows = map(p -> _flow(region, p), m.patches)
    NamedTuple{(m.patches..., :total)}((flows..., sum(flows)))
end
row_units(m::MassBalance, region) = NamedTuple{(m.patches..., :total)}(map(_ -> field_units(region, :mdotf), (m.patches..., :total)))

"""
    MomentumFlux(patch; p_ref=0, rho=nothing, every=Iterations(1), start=nothing, stop=nothing, name=nothing,
        format=CSV())

Monitor of the stream thrust through `patch`, `Σ ṁ_f U_f + (p_f - p_ref) n_f A_f` with the boundary values
of `U` and `p`; with [`Forces`](@ref), the control-volume thrust. In an incompressible run the flux and
pressure are kinematic and are scaled by `rho` (default the fluid's). Columns `x`, `y`, `z`; series
`postProcessing/momentumflux_<patch>.csv`.
"""
struct MomentumFlux{T,R,E,S,B,N,O,W} <: AbstractMonitor
    patch::Symbol
    p_ref::T
    rho::R
    every::E
    start::S
    stop::B
    name::N
    format::O
    state::W
end
MomentumFlux(patch::Symbol; p_ref=0.0, rho=nothing, every=Iterations(1), start=nothing, stop=nothing, name=nothing,
    format=CSV()) = MomentumFlux(patch, p_ref, rho, every, start, stop, name, format, nothing)
units(::Type{<:MomentumFlux}) = (p_ref=SI.of(:p), rho=SI.density)
function setup(m::MomentumFlux, region)
    kinematic = params(region.models.flow) isa AbstractIncompressible
    rho = kinematic ? something(m.rho, Float64(region.models.material.rho[1])) : 1.0
    MomentumFlux(m.patch, m.p_ref, rho, m.every, m.start, m.stop, m.name, m.format,
        (U=_boundary_values(region, :U), p=_boundary_values(region, :p)))
end
update!(::MomentumFlux, region) = nothing
function row(m::MomentumFlux, region)
    foreach(s -> _set_boundary_values!(s, region), m.state)
    Uf, pf, phi = m.state.U.φf, m.state.p.φf, _weights(MassFlux(), region)
    TF = eltype(phi)
    p_ref, rho = TF(m.p_ref), TF(m.rho)
    (; faces) = mesh(region)
    F = rho*allreduce_sum(region, patch_sum(patch_faces(region, m.patch), phi) do fID
        phi[fID]*Uf[fID] + (pf[fID] - p_ref)*faces.area[fID]*faces.normal[fID]
    end)
    (x=F[1], y=F[2], z=F[3])
end
row_units(::MomentumFlux, region) = (x=SI.force, y=SI.force, z=SI.force)

# NEW SECTION. Field extremes and averages

"""
    FieldMinMax(fields...; every=Iterations(1), start=nothing, stop=nothing, name=nothing, format=CSV())

Monitor of the minimum and maximum over the cells of each field named (the magnitude of a vector field).
Columns `<field>_min`, `<field>_max`; series `postProcessing/fieldminmax_<fields>.csv`.
"""
struct FieldMinMax{F,E,S,B,N,O} <: AbstractMonitor
    field::F
    every::E
    start::S
    stop::B
    name::N
    format::O
end
FieldMinMax(fields::Symbol...; every=Iterations(1), start=nothing, stop=nothing, name=nothing, format=CSV()) =
    FieldMinMax(fields, every, start, stop, name, format)
update!(::FieldMinMax, region) = nothing
function row(m::FieldMinMax, region)
    msh = mesh(region)
    vals = map(m.field) do name
        φ = _region_field(region, name)
        v = patch_values(c -> _magnitude(φ[c]), 1:n_owned_cells(msh), msh.faces.area)
        (_extreme(region, min, v), _extreme(region, max, v))
    end
    names = Tuple(Symbol(n, s) for n ∈ m.field for s ∈ (:_min, :_max))
    NamedTuple{names}(Tuple(x for v ∈ vals for x ∈ v))
end
row_units(m::FieldMinMax, region) = merge(map(n -> (d = field_units(region, n); NamedTuple{(Symbol(n, :_min), Symbol(n, :_max))}((d, d))), m.field)...)
_magnitude(x::Number) = x
_magnitude(x::SVector) = norm(x)

"""
    VolumeAverage(fields...; every=Iterations(1), start=nothing, stop=nothing, name=nothing, format=CSV())

Monitor of the volume-weighted mean of each field named, as [`volume_average`](@ref). Columns `<field>`,
or `<field>_x`, `_y`, `_z` for a vector field; series `postProcessing/volumeaverage_<fields>.csv`.
"""
struct VolumeAverage{F,E,S,B,N,O} <: AbstractMonitor
    field::F
    every::E
    start::S
    stop::B
    name::N
    format::O
end
VolumeAverage(fields::Symbol...; every=Iterations(1), start=nothing, stop=nothing, name=nothing, format=CSV()) =
    VolumeAverage(fields, every, start, stop, name, format)
update!(::VolumeAverage, region) = nothing
function row(m::VolumeAverage, region)
    parts = map(n -> _averaged(n, volume_average(region, n)), m.field)
    merge(parts...)
end
row_units(m::VolumeAverage, region) = merge(map(n -> _units_of(region, n, x -> _averaged(n, x)), m.field)...)
_averaged(n, x::Number) = NamedTuple{(n,)}((x,))
_averaged(n, x::AbstractVector) = NamedTuple{(Symbol(n, :_x), Symbol(n, :_y), Symbol(n, :_z))}(Tuple(x))

export FilmEnergy, FilmSurface

# NEW SECTION: the temperature of a film

"""
    FilmEnergy(; T_wall=nothing, q_wall=0, T_limits=nothing)

The temperature `T` of a thin film (`EFM`), the mean over its depth: convected by the film, conducted along it, and exchanged with the
wall below, at the temperature `T_wall` or, without one, giving the heat flux `q_wall` (W/m², into the film), and with the gas above through a
`FilmSurface` interface. `ConjugateHeat()` between a solid and `:film => :underside` takes the wall from the solid. Needs `cp` and `kappa`
of its `Newtonian` material. `T_limits = (Tmin, Tmax)` clamps the temperature.
"""
struct FilmEnergy{W,Q,L} <: AbstractEnergyModel
    T_wall::W
    q_wall::Q
    T_limits::L
end
FilmEnergy(; T_wall=nothing, q_wall=0.0, T_limits=nothing) = FilmEnergy(T_wall, q_wall, T_limits)
units(::Type{<:FilmEnergy}) = (T_wall=SI.temperature, q_wall=SI.heat_flux, T_limits=SI.temperature)

_exchange_fields(names...) = NamedTuple{names}((work_field(ScalarField; units=SI.temperature), work_field(ScalarField)))
fields(::FilmEnergy) = (T=FieldSpec(ScalarField; units=SI.temperature, predicted=false),
    _exchange_fields(:T_gas, :h_gas)..., _exchange_fields(:T_under, :h_under)...) # and the conductances (W/m²/K) beyond the film
dependencies(::Type{<:FilmEnergy}) = (:h, :hf, :U, :wall_velocity, :film_flux)
slot(::FilmEnergy) = AfterFlow()

# ∂(hT)/∂t + ∇⋅(hU T) - ∇⋅(αh ∇T) = [H_g(T_g - T) + H_w(T_w - T) + q_w]/ρcₚ
function setup(m::FilmEnergy, state)
    (; T, h, hf, U, wall_velocity, film_flux, T_gas, h_gas, T_under, h_under, region) = state
    F = value_type(mesh(region))
    depth = FilmDepth(region.models, F)
    isnothing(m.T_wall) || (initialise!(T_under, m.T_wall); initialise!(h_under, Inf))
    ρcp, q, α = depth.ρcp, F(m.q_wall), depth.κ/depth.ρcp
    half, H, S = (ScalarField(region) for _ ∈ 1:3)
    ε = eps(F)*α/depth.h_min
    T_eqn = Equation(Time(h, T) + Divergence(film_flux, T) - Laplacian(Pointwise(h -> α*h, hf), T) + Si(H, T) == Source(S);
        region, bounds=something(m.T_limits, ()))
    (; T_eqn, half, H, S, depth, ρcp, q, ε)
end

update!(m::Bound{<:FilmEnergy}) = (linearise!(m); solve!(m.T_eqn))
function linearise!(m::Bound{<:FilmEnergy})
    (; T, h, U, wall_velocity, T_gas, h_gas, T_under, h_under, half, H, S, depth, ρcp, q, ε) = m
    @. half = conductance($(Ref(depth)), U - wall_velocity, h)
    # a dry cell takes no heat from q, and by ε keeps its temperature where nothing else gives it one
    @. H = (harmonic(h_gas, half) + harmonic(h_under, half))/ρcp + ε*(h <= depth.h_min)
    @. S = (harmonic(h_gas, half)*T_gas + harmonic(h_under, half)*T_under + q*(h > depth.h_min))/ρcp + ε*(h <= depth.h_min)*T
end

# what the profile of a film across its depth gives, in the precision F: its closure and properties
struct FilmDepth{C,T,K}
    closure::C
    ν::T
    ρ::T
    ρcp::K # with κ `nothing` where it has no temperature
    κ::K
    h_min::T
end
function FilmDepth(model, F)
    (; rho, cp, kappa) = m = ModelFramework.params(model.material)
    heat = ModelFramework.params(model.energy) isa FilmEnergy
    FilmDepth(ModelFramework.params(model.turbulence), F(kinematic_viscosity(m)), F(rho), heat ? F(rho*cp) : nothing, heat ? F(kappa) : nothing,
        F(ModelFramework.params(model.flow).h_crit))
end
# (W/m²/K) between the mean of the film and either of its surfaces
@inline conductance((; closure, ν, ρcp, κ, h_min)::FilmDepth, v, h) = heat_conductance(closure, norm(v), max(h, h_min), ν, κ, ρcp)

# a side of `ConjugateHeat` that is a film
function conducting_side(e::FilmEnergy, model, patch)
    on_surface(getfield(patch, :mesh)) || throw(ArgumentError("no heat is exchanged through the edge of a film: join its `:surface` or `:underside`"))
    isnothing(e.T_wall) || throw(ArgumentError("ConjugateHeat() gives the wall of the film its temperature: leave `T_wall` out of FilmEnergy"))
    FilmDepth(model, value_type(model.domain))
end
conducting_fields(::FilmDepth) = (T=:T, h=:h, U=:U, Uw=:wall_velocity)
@inline cell_conductance(d::FilmDepth, face, data) = (i = face.cell; conductance(d, data.U[i] - data.Uw[i], data.h[i]))
@inline temperature_slope(::FilmDepth, data, cell) = one(data.T[cell])
@inline in_equation(d::FilmDepth, q) = q/d.ρcp
receivers(::PlainConjugateHeat, side, fields) = (h=fields.h_under.values, T=fields.T_under.values)
receivers(::ConjugateHeat, side, fields) = throw(ArgumentError("ConjugateHeat(extra_flux=...) does not join a film: give the film the heat by FilmEnergy(q_wall=...)"))

# NEW SECTION: a film under a gas

"""
    FilmSurface()

A film under the flow of a gas, `Interface(:gas => :floor, :film; law=FilmSurface())`, the film on the `surface_mesh` of the patch: the gas
drives the film by the shear of its velocity profile (with the eddy viscosity of its turbulence model and wall functions) and
its pressure, and moves over the patch at the velocity of the film's surface. With an energy model in both regions they
exchange heat as by [`ConjugateHeat`](@ref), whose flux `Q` the balance of the interface measures. The patch is a wall for the
turbulence model, whose fields need their conditions there; the mesh of the gas does not follow the thickness of the film.
"""
struct FilmSurface{H,S} <: AbstractInterfaceLaw
    heat::H
    own::S # what a side is, set when it binds
end
FilmSurface() = FilmSurface(ConjugateHeat(), nothing)
units(::Type{<:FilmSurface}) = (;)
struct GasOver
    kinematic::Bool # its pressure
end

coupled_fields(::FilmSurface, model) = ModelFramework.params(model.energy) isa Union{Nothing,Isothermal} ? (:U,) : (:U, :T)
maps(::FilmSurface) = (Conformal,)
sends(::FilmSurface, ::Side) = (:h, :T)
sends(::FilmSurface, ::Side{K,:U}) where K = (:x, :y, :z, :p)
flux_name(::FilmSurface, side) = :Q
flux_name(::FilmSurface, ::Side{K,:U}) where K = nothing
acts_as_wall(::FilmSurface, ::Side{K,:U}) where K = true

function bind_side(law::FilmSurface, side, model, patch)
    flow = ModelFramework.params(model.flow)
    flow isa EFM && return FilmSurface(law.heat, FilmDepth(model, value_type(model.domain)))
    flow isa Union{AbstractIncompressible,AbstractCompressible} || throw(ArgumentError("FilmSurface() joins a film (EFM) and an Incompressible(), " *
        "WeaklyCompressible() or Compressible() flow; this region has flow = $(nameof(typeof(flow)))"))
    ModelFramework.params(model.energy) isa Union{Nothing,Isothermal} || (law = FilmSurface(bind_side(law.heat, side, model, patch), nothing))
    FilmSurface(law.heat, GasOver(isnothing(momentum_density(flow))))
end
_heat(law::FilmSurface{<:Any,<:FilmDepth}) = ConjugateHeat(nothing, law.heat.dT_ref, law.own)
_heat(law) = law.heat

dependencies(law::FilmSurface, side) = dependencies(_heat(law), side)
@inline sent(law::FilmSurface, side, face, data) = sent(_heat(law), side, face, data)
@inline boundary_laws(law::FilmSurface, side, face, data) = boundary_laws(_heat(law), side, face, data)
@inline coupled_flux(law::FilmSurface, side, face, data) = coupled_flux(_heat(law), side, face, data)
@inline flux_scale(law::FilmSurface, side, face, data) = flux_scale(_heat(law), side, face, data)
@inline implicit_exchange(law::FilmSurface, side, face, data) = implicit_exchange(_heat(law), side, face, data)
receivers(::FilmSurface, side, fields) = (h=fields.h_gas.values, T=fields.T_gas.values)
receivers(::FilmSurface, ::Side{K,:U}, (; tau_gas, p_gas)) where K =
    (x=tau_gas.x.values, y=tau_gas.y.values, z=tau_gas.z.values, p=p_gas.values)

# the gas: its shear on the film and its pressure; it moves with the surface of the film
const OverFilm = FilmSurface{<:Any,GasOver}
dependencies(::OverFilm, ::Side{K,:U}) where K = (U=:U, Uf=:Uf, nuf=:nuf, nutf=:nutf, rhof=:rhof, pf=:pf)
@inline function sent(law::OverFilm, ::Side{K,:U}, face, data) where K
    f, ρ = face.index, data.rhof[face.index]
    x, y, z = ρ*(data.nuf[f] + data.nutf[f])*tangential(data.U[face.cell] - data.Uf[f], face.normal)/face.delta
    (; x, y, z, p=law.own.kinematic ? ρ*data.pf[f] : data.pf[f])
end
@inline boundary_laws(::OverFilm, ::Side{K,:U}, face, data) where K = (i = face.patch_index; (; x, y, z) = data.other; Value(SVector(x[i], y[i], z[i])))

# the film: the velocity of its surface, that of the wall where it is dry
const UnderGas = FilmSurface{<:Any,<:FilmDepth}
dependencies(::UnderGas, ::Side{K,:U}) where K = (U=:U, Uw=:wall_velocity, h=:h, tau=:tau_gas)
@inline function sent((; own)::UnderGas, ::Side{K,:U}, face, data) where K
    (; closure, ν, ρ, h_min), i = own, face.cell
    Uw, h = data.Uw[i], data.h[i]
    x, y, z = h > h_min ? surface_velocity(closure, data.U[i], Uw, data.tau[i]/ρ, h, ν) : Uw
    (; x, y, z, p=zero(x))
end
@inline coupled_flux(::Union{OverFilm,UnderGas}, ::Side{K,:U}, face, data) where K = zero(face.area)
@inline flux_scale(::Union{OverFilm,UnderGas}, ::Side{K,:U}, face, data) where K = zero(face.area)

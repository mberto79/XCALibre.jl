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
slot(::FilmEnergy) = AfterFlow()
heat_scale(::FilmEnergy, material) = material.rho*material.cp

@maths function start!((; T_under, h_under, T_wall)::FilmEnergy)
    isnothing(T_wall) || (initialise!(T_under, T_wall); initialise!(h_under, Inf))
end

# ∂(hT)/∂t + ∇⋅(hU T) - ∇⋅(αh ∇T) = [H_g(T_g - T) + H_w(T_w - T) + q_w]/ρcₚ
@maths function update!((; T, h, U, wall_velocity, film_flux, T_gas, h_gas, T_under, h_under, q_wall, T_limits, self)::FilmEnergy)
    film = once(FilmDepth, self.region.models, value_type(T))
    (; ρcp, κ, h_min) = film
    half = conductance.(film, U - wall_velocity, h)
    H_g, H_w = harmonic.(h_gas, half), harmonic.(h_under, half)
    # a dry cell takes no heat from q, and by ε keeps its temperature where nothing else gives it one
    dry, ε = h <= h_min, eps(κ)*κ/ρcp/h_min
    T_eqn = Time(h, T) + Divergence(film_flux, T) - Laplacian(κ/ρcp*h, T) + Si((H_g + H_w)/ρcp + ε*dry, T) == (H_g*T_gas + H_w*T_under + q_wall*(1 - dry))/ρcp + ε*dry*T
    solve!(T_eqn; bounds=something(T_limits, ()))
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
@maths cell_conductance((; U, wall_velocity, h, self)::FilmDepth, here) = conductance(self, U - wall_velocity, h)
@maths temperature_slope((; T)::FilmDepth, here) = one(T)
@inline in_equation(d::FilmDepth, q) = q/d.ρcp
receivers(::PlainConjugateHeat, side, fields) = (h=fields.h_under, T=fields.T_under)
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

acting(law::FilmSurface, side) = _heat(law)
acting(law::FilmSurface, ::Side{K,:U}) where K = law
parts_of(::FilmSurface) = ()
for f ∈ (:sent, :boundary_law, :coupled_flux, :flux_scale, :implicit_exchange)
    @eval @inline $f(law::FilmSurface, side, here) = $f(_heat(law), side, here)
end
@inline implicit_exchange(::FilmSurface, ::Side{K,:U}, here) where K = nothing
receivers(::FilmSurface, side, fields) = (h=fields.h_gas, T=fields.T_gas)
receivers(::FilmSurface, ::Side{K,:U}, (; tau_gas, p_gas)) where K =
    (; tau_gas.x, tau_gas.y, tau_gas.z, p=p_gas)

# the gas: its shear on the film and its pressure; it moves with the surface of the film
const OverFilm = FilmSurface{<:Any,GasOver}
@maths function sent((; U, Uf, nuf, nutf, rhof, pf, normal, delta, own)::OverFilm, ::Side{K,:U}) where K
    x, y, z = rhof*(nuf + nutf)*tangential(U - Uf, normal)/delta
    (; x, y, z, p=own.kinematic ? rhof*pf : pf)
end
@maths boundary_law((; other)::OverFilm, ::Side{K,:U}) where K = Value(SVector(other.x, other.y, other.z))

# the film: the velocity of its surface, that of the wall where it is dry
const UnderGas = FilmSurface{<:Any,<:FilmDepth}
@maths function sent((; U, wall_velocity, h, tau_gas, own)::UnderGas, ::Side{K,:U}) where K
    (; closure, ν, ρ, h_min) = own
    x, y, z = h > h_min ? surface_velocity(closure, U, wall_velocity, tau_gas/ρ, h, ν) : wall_velocity
    (; x, y, z, p=zero(x))
end
@maths coupled_flux((; area)::Union{OverFilm,UnderGas}, ::Side{K,:U}) where K = zero(area)
@maths flux_scale((; area)::Union{OverFilm,UnderGas}, ::Side{K,:U}) where K = zero(area)

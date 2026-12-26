export AbstractModelContainer
export AbstractTurbulenceModel
export AbstractRANSModel, RANS
export AbstractLESModel, LES
export AbstractDummyTurbulenceModel

abstract type AbstractModelContainer end
abstract type AbstractTurbulenceModel end
abstract type AbstractRANSModel <: AbstractTurbulenceModel end
abstract type AbstractLESModel <: AbstractTurbulenceModel end
abstract type AbstractDummyTurbulenceModel <: AbstractTurbulenceModel end

Base.show(io::IO, model::AbstractTurbulenceModel) = print(io, typeof(model).name.wrapper)

# Models 
"""
    RANS <: AbstractRANSModel

Abstract RANS model type for consturcting RANS models.

### Fields
- 'args' -- Model arguments.
"""
struct RANS{T,ARG} <:AbstractModelContainer 
    args::ARG
end

"""
    LES <: AbstractLESModel

Abstract LES model type for constructing LES models.

### Fields
- 'args' -- Model arguments.
"""
struct LES{T,ARG} <:AbstractModelContainer 
    args::ARG
end

check_time_model(time, turbulence) = nothing
check_time_model(::Steady, ::LES{T}) where T = throw(ArgumentError(
    "LES{$(nameof(T))} needs time = Transient(): an LES model resolves unsteady eddies, so a steady run is not defined"))

# face fields a restart rebuilds from restored cell fields, as the model's last iteration left them
restart_turbulence!(turbulence, model, config, time) = nothing

"""
    eddy_viscosity!(turbulenceModel, model, S, time, config)

Sets ν_t (cell and face) from the current fields without advancing any transport equation.
"""
eddy_viscosity!(m, model, S, time, config) = turbulence!(m, model, S, nothing, time, config)

# fields a solver treats explicitly: ν_t and, under Crank-Nicolson, the lagged copies a
# transport model takes its coefficients from
explicit_fields(m, model) = (_eddy_fields(model.turbulence)..., _lag_pairs(m, model)...)
_eddy_fields(t) = hasproperty(t, :nutf) ? (t.nut, t.nutf) : ()
_lag_pairs(m, model) = hasproperty(m, :levels) && !isnothing(m.levels) ?
    Tuple(m.levels.lag[k] => getproperty(model.turbulence, k) for k ∈ keys(m.levels.lag)) : ()

# NEW SECTION: density and mass flux of the transported turbulence scalars

# The scalars are solved per unit volume, ∂(ρk)/∂t + ∇·(ṁk): `flux` is the mass flux ṁ of the convection
# terms, equal to ρ_f times the solver's volume flux in an incompressible flow, and `rho0` is ρⁿ
struct MassFlux{F,P,R,C}
    flux::F
    solver_flux::P
    rho0::R
    started::C # false until ρⁿ of a completed step is held
end

_carries_mass(::AbstractIncompressible) = false
_carries_mass(fluid) = true # compressible solvers pass ṁ, the multiphase solver the mixture's ṁ

MassFlux(mesh, fluid, solver_flux) = MassFlux(
    _carries_mass(fluid) ? solver_flux : FaceScalarField(mesh, store_mesh=false), solver_flux,
    fluid.rho isa ConstantScalar ? fluid.rho : ScalarField(mesh, store_mesh=false), Ref(false))

function update_mass_flux!(m::MassFlux, fluid)
    m.flux === m.solver_flux || (@. m.flux.values = fluid.rhof.values*m.solver_flux.values)
    m.started[] || store_density!(m, fluid)
    nothing
end

store_density!(m::MassFlux{F,P,<:ConstantScalar}, fluid) where {F,P} = nothing
store_density!(m::MassFlux, fluid) = (copyto!(m.rho0.values, fluid.rho.values); m.started[] = true; nothing)

# a transport model's lagged copies and old levels of its fields, for Crank-Nicolson only
transport_levels(eqn, fields, mesh) = is_crank_nicolson_time(eqn) ?
    (lag=map(f -> ScalarField(mesh), fields), old=map(f -> ScalarField(mesh), fields)) : nothing
is_crank_nicolson_time(eqn) = unwrap_eqn(eqn).model.terms[1].type isa Time{CrankNicolson}

# coefficients from the lagged copies (kept positive), old levels kept for the Time terms
lagged_coefficients!(::Nothing, fields) = nothing
function lagged_coefficients!(levels, fields)
    foreach(levels.old, fields, levels.lag) do o, f, l
        copyto!(o.values, f.values)
        @. f.values = ifelse(l.values > 0, l.values, o.values)
    end
end
old_level(::Nothing, name, f) = f
old_level(levels, name, f) = levels.old[name]

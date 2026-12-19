# The 0.7 spellings of the parts of `Physics` (`fluid=`, `solid=`, `momentum=`), translated into flows and
# materials by legacy_api.jl. Removed with the 0.8.0 cutover.

export Fluid, Solid, Momentum, Viscosity
export Incompressible_MRF, SupersonicFlow, Multiphase, Uniform, NonUniform
export Phase, ConstEos, ConstMu, Gravity, Mixture, ConstantViscosity, SutherlandViscosity
export AbstractEosModel, AbstractViscosityModel, AbstractMultiphaseModel

struct Fluid{T,ARG}
    args::ARG
end
struct Solid{T,ARG}
    args::ARG
end
struct Momentum{T,ARG}
    args::ARG
end
struct Viscosity{T,ARG}
    args::ARG
end

struct Incompressible_MRF end
struct SupersonicFlow end
struct Multiphase end
struct Uniform end
struct NonUniform end
struct ConstantViscosity end
struct SutherlandViscosity end

abstract type AbstractEosModel end
abstract type AbstractViscosityModel end
abstract type AbstractMultiphaseModel end

_args(T, nt) = T{typeof(nt)}(nt)
Fluid{Incompressible}(; nu, rho=1.0) = _args(Fluid{Incompressible}, (; nu, rho))
Fluid{Incompressible_MRF}(; nu, rho=1.0, refFrames) = _args(Fluid{Incompressible_MRF}, (; nu, rho, refFrames))
Fluid{WeaklyCompressible}(; nu, cp, gamma, Pr) = _args(Fluid{WeaklyCompressible}, (; nu, cp, gamma, Pr))
Fluid{Compressible}(; nu=1e-5, cp=1005.0, gamma=1.4, Pr=0.7) = _args(Fluid{Compressible}, (; nu, cp, gamma, Pr))
Fluid{SupersonicFlow}(; nu=1e-5, cp=1005.0, gamma=1.4, Pr=0.7) = _args(Fluid{SupersonicFlow}, (; nu, cp, gamma, Pr))
Fluid{Multiphase}(; phases, model, kwargs...) = _args(Fluid{Multiphase}, (; phases, model, kwargs...))
Solid{Uniform}(; k, cp=0.0, rho=0.0) = _args(Solid{Uniform}, (; k, cp, rho))
Solid{NonUniform}(; material=nothing, k=nothing, cp=nothing, rho) = _args(Solid{NonUniform}, (; material, rho, k, cp))
Viscosity{ConstantViscosity}(; nu) = _args(Viscosity{ConstantViscosity}, (; nu))
Viscosity{SutherlandViscosity}(; mu_ref, T_ref, S) = _args(Viscosity{SutherlandViscosity}, (; mu_ref, T_ref, S))
Momentum{EFM}(; σ, β, θm, gravity, h_crit=1e-10, h_floor=1e-15, capillary_dt=Inf, wetting_mode="hard") =
    _args(Momentum{EFM}, (; σ, β, θm, gravity, h_crit, h_floor, capillary_dt, wetting_mode))

@kwdef struct ConstEos{T} <: AbstractEosModel
    rho::T
end
@kwdef struct ConstMu{T} <: AbstractViscosityModel
    mu::T
end
struct Phase{E,V}
    rho::E
    mu::V
end
Phase(; rho, mu) = Phase(rho isa Real ? ConstEos(rho) : rho, mu isa Real ? ConstMu(mu) : mu)

@kwdef struct Gravity{V}
    g::V
end
@kwdef struct Mixture{T} <: AbstractMultiphaseModel
    diameter::T = 1.0e-3
end
struct LegacyVOF{T1,T2} <: AbstractMultiphaseModel
    sigma::T1
    cAlpha::T2
end

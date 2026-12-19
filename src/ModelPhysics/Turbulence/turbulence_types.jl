export AbstractTurbulenceModel
export AbstractRANSModel
export AbstractLESModel
export AbstractDummyTurbulenceModel

abstract type AbstractTurbulenceModel <: AbstractModel end
abstract type AbstractRANSModel <: AbstractTurbulenceModel end
abstract type AbstractLESModel <: AbstractTurbulenceModel end
abstract type AbstractDummyTurbulenceModel <: AbstractTurbulenceModel end

Base.show(io::IO, model::AbstractTurbulenceModel) = print(io, typeof(model).name.wrapper)


check_time_model(time, turbulence) = nothing
check_time_model(::Steady, m::AbstractLESModel) = throw(ArgumentError(
    "$(nameof(typeof(m))) needs time = Transient(): an LES model resolves unsteady eddies, so a steady run is not defined"))

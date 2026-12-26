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

# an LES model resolves eddies that the face memory of the flux would drain
default_flux_memory(turbulence) = FullFluxMemory()
default_flux_memory(::AbstractLESModel) = NoFluxMemory()

# the face values of ν_t after its cells that a wall function sets
face_viscosity!(nutface) = (cell_values!(nutface); interpolate!(nutface))

export AbstractModelContainer
export AbstractTurbulenceModel
export AbstractRANSModel, RANS
export AbstractLESModel, LES
export AbstractDummyTurbulenceModel

abstract type AbstractModelContainer end
abstract type AbstractTurbulenceModel <: AbstractModel end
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
RANS{T}(model::AbstractTurbulenceModel) where T = RANS{T,typeof(model)}(model)

"""
    LES <: AbstractLESModel

Abstract LES model type for constructing LES models.

### Fields
- 'args' -- Model arguments.
"""
struct LES{T,ARG} <:AbstractModelContainer 
    args::ARG
end
LES{T}(model::AbstractTurbulenceModel) where T = LES{T,typeof(model)}(model)

# the model's declared fields on the mesh of today's Physics (until 0.8.0)
(c::Union{RANS{<:Any,<:AbstractTurbulenceModel},LES{<:Any,<:AbstractTurbulenceModel}})(mesh) = Declared(c.args, mesh)

check_time_model(time, turbulence) = nothing
check_time_model(::Steady, ::LES{T}) where T = throw(ArgumentError(
    "LES{$(nameof(T))} needs time = Transient(): an LES model resolves unsteady eddies, so a steady run is not defined"))

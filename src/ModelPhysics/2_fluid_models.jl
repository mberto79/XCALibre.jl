export AbstractFluid, AbstractIncompressible, AbstractCompressible
export Fluid
export Incompressible, Incompressible_MRF, WeaklyCompressible, Compressible
export Phase, Fluid, Multiphase
export AbstractEosModel, AbstractViscosityModel
export AbstractMultiphaseModel, VOF, Mixture
export Incompressible, WeaklyCompressible, Compressible, SupersonicFlow

abstract type AbstractFluid end
abstract type AbstractIncompressible <: AbstractFluid end
abstract type AbstractCompressible <: AbstractFluid end
abstract type AbstractMultiphase <: AbstractFluid end

abstract type AbstractPhase <: AbstractMultiphase end
abstract type AbstractEosModel <: AbstractModel end
abstract type AbstractViscosityModel <: AbstractModel end
abstract type AbstractMultiphaseModel end


Base.show(io::IO, fluid::AbstractFluid) = print(io, typeof(fluid).name.wrapper)


"""
    Fluid <: AbstractFluid

Abstract fluid model type for constructing new fluid models.

### Fields
- 'args' -- Model arguments.

"""
struct Fluid{T,ARG}
    args::ARG
end

"""
    Incompressible <: AbstractIncompressible

Incompressible fluid model containing fluid field parameters for incompressible flows.

### Fields
- 'nu'   -- Fluid kinematic viscosity.
- 'rho'  -- Fluid density.

### Examples
- `Fluid{Incompressible}(nu=0.001, rho=1.0)` - Constructor with default values.
"""
@kwdef struct Incompressible{S1, S2, F1, F2} <: AbstractIncompressible
    nu::S1
    rho::S2
    nuf::F1
    rhof::F2
end
Adapt.@adapt_structure Incompressible

Fluid{Incompressible}(; nu, rho=1.0) = begin
    coeffs = (nu=nu, rho=rho)
    ARG = typeof(coeffs)
    Fluid{Incompressible,ARG}(coeffs)
end

(fluid::Fluid{Incompressible, ARG})(mesh) where ARG = begin
    coeffs = fluid.args
    (; rho, nu) = coeffs
    scalar = ScalarFloat(mesh)
    nu = ConstantScalar(scalar(nu))
    nuf = nu
    rho = ConstantScalar(scalar(rho))
    rhof = rho
    Incompressible(nu, rho, nuf, rhof)
end

"""
    Incompressible_MRF <: AbstractIncompressible

Incompressible fluid model containing fluid field parameters for incompressible flows that utilise multiple reference frames (MRF).

### Fields
- 'nu'   -- Fluid kinematic viscosity.
- 'rho'  -- Fluid density.
- 'frames' -- Reference frames information.

### Examples
- `Fluid{Incompressible}(nu=0.001, rho=1.0)` - Constructor with default values.
"""
@kwdef struct Incompressible_MRF{S1, S2, F1, F2, RefFrames} <: AbstractIncompressible
    nu::S1
    rho::S2
    nuf::F1
    rhof::F2
    refFrames::RefFrames
end
Adapt.@adapt_structure Incompressible_MRF

Fluid{Incompressible_MRF}(; nu, rho=1.0, refFrames) = begin
    coeffs = (nu=nu, rho=rho, refFrames=refFrames)
    ARG = typeof(coeffs)
    Fluid{Incompressible_MRF,ARG}(coeffs)
end

(fluid::Fluid{Incompressible_MRF, ARG})(mesh) where ARG = begin
    coeffs = fluid.args
    (; rho, nu, refFrames) = coeffs
    scalar = ScalarFloat(mesh)
    nu = ConstantScalar(scalar(nu))
    nuf = nu
    rho = ConstantScalar(scalar(rho))
    rhof = rho
    Incompressible_MRF(nu, rho, nuf, rhof, refFrames)
end

"""
    WeaklyCompressible <: AbstractCompressible

Weakly compressible fluid model containing fluid field parameters for weakly compressible 
    flows with constant parameters - ideal gas with constant viscosity.

### Fields
- 'nu'   -- Fluid kinematic viscosity.
- 'cp'   -- Fluid specific heat capacity.
- `gamma` -- Ratio of specific heats.
- `Pr`   -- Fluid Prandtl number.

### Examples
- `Fluid{WeaklyCompressible}(; nu=1E-5, cp=1005.0, gamma=1.4, Pr=0.7)` - Constructor with 
default values.
"""
struct WeaklyCompressible{S1, S2, F1, F2, T, VM} <: AbstractCompressible
    nu::S1
    rho::S2
    nuf::F1
    rhof::F2
    cp::T
    gamma::T
    Pr::T
    R::T
    visc_model::VM
end
Adapt.@adapt_structure WeaklyCompressible

Fluid{WeaklyCompressible}(; nu, cp, gamma, Pr) = begin
    coeffs = (nu=nu, cp=cp, gamma=gamma, Pr=Pr)
    ARG = typeof(coeffs)
    Fluid{WeaklyCompressible,ARG}(coeffs)
end

(fluid::Fluid{WeaklyCompressible, ARG})(mesh) where ARG = begin
    coeffs = fluid.args
    (; nu, cp, gamma, Pr) = coeffs
    cp = ConstantScalar(cp)
    gamma = ConstantScalar(gamma)
    Pr = ConstantScalar(Pr)
    R = ConstantScalar(cp.values*(1.0 - (1.0/gamma.values)))
    nu, nuf, visc_model = initialise_viscosity(nu, mesh)
    rho = ScalarField(mesh)
    rhof = FaceScalarField(mesh)
    WeaklyCompressible(nu, rho, nuf, rhof, cp, gamma, Pr, R, visc_model)
end

"""
    Compressible <: AbstractCompressible

Compressible fluid model containing fluid field parameters for compressible flows with 
    constant parameters - ideal gas with constant viscosity.

### Fields
- 'nu'   -- Fluid kinematic viscosity.
- 'cp'   -- Fluid specific heat capacity.
- `gamma` -- Ratio of specific heats.
- `Pr`   -- Fluid Prantl number.

### Examples
- `Fluid{Compressible}(; nu=1E-5, cp=1005.0, gamma=1.4, Pr=0.7)` - Constructur with default values.
"""
@kwdef struct Compressible{S1, S2, F1, F2, T, VM} <: AbstractCompressible
    nu::S1
    rho::S2
    nuf::F1
    rhof::F2
    cp::T
    gamma::T
    Pr::T
    R::T
    visc_model::VM
end
Adapt.@adapt_structure Compressible

Fluid{Compressible}(; nu=1E-5, cp=1005.0, gamma=1.4, Pr=0.7 ) = begin
    coeffs = (nu=nu, cp=cp, gamma=gamma, Pr=Pr)
    ARG = typeof(coeffs)
    Fluid{Compressible,ARG}(coeffs)
end

(fluid::Fluid{Compressible, ARG})(mesh) where ARG = begin
    coeffs = fluid.args
    (; nu, cp, gamma, Pr) = coeffs
    cp = ConstantScalar(cp)
    gamma = ConstantScalar(gamma)
    Pr = ConstantScalar(Pr)
    R = ConstantScalar(cp.values*(1.0 - (1.0/gamma.values)))
    nu, nuf, visc_model = initialise_viscosity(nu, mesh)
    rho = ScalarField(mesh)
    rhof = FaceScalarField(mesh)
    Compressible(nu, rho, nuf, rhof, cp, gamma, Pr, R, visc_model)
end


"""
    Phase <: AbstractPhase

Configuration structure for a single fluid phase.

### Fields
- `rho` -- Density model (Equation of State) for the phase.
- `mu`  -- Viscosity model for the phase.
"""
struct Phase{E<:AbstractEosModel, V<:AbstractViscosityModel} <: AbstractPhase
    rho::E
    mu::V
end

function Phase(; rho, mu) # Covers all combinations e.g. mu=1.8e-5 or mu=SutherlandModel() etc
    rho_model = rho isa AbstractFloat ? ConstEos(rho) : rho
    mu_model = mu  isa AbstractFloat ? ConstMu(mu) : mu
    return Phase(rho_model, mu_model)
end

@kwdef struct PhaseState{E<:AbstractEosModel, V<:AbstractViscosityModel, S1,S2,S3,S4,S5} <: AbstractPhase
    rho_model::E
    mu_model::V

    rho::S1
    mu::S2
    k::S3
    cp::S4
    beta::S5
end
Adapt.@adapt_structure PhaseState


function build_phase(phase_setup::Phase, mesh)
    rho   = phase_setup.rho isa ConstEos ? ConstantScalar(phase_setup.rho.rho) : ScalarField(mesh)
    mu    = phase_setup.mu  isa ConstMu ? ConstantScalar(phase_setup.mu.mu) : ScalarField(mesh)
    k     = ScalarField(mesh)
    cp    = ScalarField(mesh)
    beta  = ScalarField(mesh)

    return PhaseState(
        rho_model = phase_setup.rho,
        mu_model = phase_setup.mu,
        rho=rho,
        mu=mu,
        k=k,
        cp=cp,
        beta=beta
    )
end

"""
    VOF(; sigma=0.0, cAlpha=1.0) <: AbstractMultiphaseModel

Volume-of-Fluid interface-capturing settings.

### Fields
- `sigma`  -- Surface tension coefficient [N/m].
- `cAlpha` -- Interface compression coefficient (MULES), default is 1.0.
"""
@kwdef struct VOF{T1,T2} <: AbstractMultiphaseModel
    sigma::T1  = 0.0
    cAlpha::T2 = 1.0
end
Adapt.@adapt_structure VOF

"""
    Mixture(; diameter=1.0e-3) <: AbstractMultiphaseModel

Manninen drift-flux mixture-model settings.

### Fields
- `diameter` -- Dispersed-phase particle/bubble diameter [m].
"""
@kwdef struct Mixture{T1} <: AbstractMultiphaseModel
    diameter::T1 = 1.0e-3
end
Adapt.@adapt_structure Mixture

"""
    Multiphase <: AbstractMultiphase

Multiphase fluid model containing multiple phases and their interaction properties.

### Fields
- 'model'              -- Multiphase model selecting the solver pathway (`VOF` or `Mixture`).
- 'phases'             -- Tuple of PhaseState structures.
- 'physics_properties' -- NamedTuple of physical models (drag, surface tension, etc.).
- 'volume_fraction'    -- Index of the phase tracked by the volume fraction field.
- 'alpha'              -- Volume fraction ScalarField.
- 'alphaf'             -- Volume fraction FaceScalarField.
- 'rho'                -- Mixture density ScalarField.
- 'rhof'               -- Mixture density FaceScalarField.
- 'nu'                 -- Mixture kinematic viscosity ScalarField.
- 'nuf'                -- Mixture kinematic viscosity FaceScalarField.
- 'p_rgh'              -- Dynamic pressure ScalarField.
- 'p_rghf'             -- Dynamic pressure FaceScalarField.
"""
@kwdef struct Multiphase{M,P1,P2,S1,F1,S2,F2,S3,F3,S4,F4} <: AbstractMultiphase
    model::M
    phases::P1
    physics_properties::P2
    volume_fraction::Int
    alpha::S1
    alphaf::F1
    rho::S2
    rhof::F2
    nu::S3
    nuf::F3
    p_rgh::S4
    p_rghf::F4
end
Adapt.@adapt_structure Multiphase

Fluid{Multiphase}(; phases::NTuple{2, Phase}, model=nothing, kwargs...) = begin
    @assert model isa AbstractMultiphaseModel "Expected `model = VOF(...)` or `model = Mixture(...)`, got: $(typeof(model))"
    coeffs = (; phases, model, kwargs...)
    ARG = typeof(coeffs)
    Fluid{Multiphase, ARG}(coeffs)
end

(fluid::Fluid{Multiphase, ARG})(mesh) where {ARG} = begin
    coeffs = fluid.args
    physics_properties = Base.structdiff(coeffs, (phases = nothing, model = nothing))

    phase_setups = coeffs.phases
    @assert phase_setups isa Tuple{Phase, Phase} "Phases must be a plain Tuple of exactly two Phase objects, e.g. (Phase(...), Phase(...))"

    volume_fraction = 1  # First phase is always the tracked phase

    build_multiphase(coeffs.model, phase_setups, physics_properties, mesh, volume_fraction)
end

build_property(property, mesh) = property
build_property(setup::Gravity, mesh) = build_gravityModel(setup, mesh)

function build_multiphase(model::AbstractMultiphaseModel, phase_setups::Tuple{<:AbstractPhase, <:AbstractPhase}, physics_properties_setup::NamedTuple, mesh, volume_fraction::Int)
    phases = map(setup -> build_phase(setup, mesh), phase_setups)

    built_properties = map(prop_setup -> build_property(prop_setup, mesh), physics_properties_setup)

    alpha  = ScalarField(mesh)
    alphaf = FaceScalarField(mesh)

    rho  = ScalarField(mesh)
    rhof = FaceScalarField(mesh)

    nu  = ScalarField(mesh)
    nuf = FaceScalarField(mesh)

    p_rgh  = ScalarField(mesh)
    p_rghf = FaceScalarField(mesh)

    Multiphase(model=model, phases=phases, physics_properties=built_properties, volume_fraction=volume_fraction, alpha=alpha, alphaf=alphaf, rho=rho, rhof=rhof, nu=nu, nuf=nuf, p_rgh=p_rgh, p_rghf=p_rghf)
end

"""
    SupersonicFlow <: AbstractCompressible

Fluid model for density-based (explicit) supersonic flow solver.
Uses Rusanov (Local Lax-Friedrichs) flux with Forward Euler time integration.

### Fields
- `nu`    -- Kinematic viscosity (ConstantScalar).
- `rho`   -- Density field (ScalarField, updated each iteration).
- `nuf`   -- Face kinematic viscosity.
- `rhof`  -- Face density field.
- `cp`    -- Specific heat at constant pressure (ConstantScalar).
- `gamma` -- Ratio of specific heats (ConstantScalar).
- `Pr`    -- Prandtl number (ConstantScalar).
- `R`     -- Specific gas constant cp*(1 - 1/gamma) (ConstantScalar).

### Examples
- `Fluid{SupersonicFlow}(nu=1E-5, cp=1005.0, gamma=1.4, Pr=0.7)` - Constructor with default values.
"""
struct SupersonicFlow{S1, S2, F1, F2, T} <: AbstractCompressible
    nu::S1
    rho::S2
    nuf::F1
    rhof::F2
    cp::T
    gamma::T
    Pr::T
    R::T
end
Adapt.@adapt_structure SupersonicFlow

Fluid{SupersonicFlow}(; nu=1E-5, cp=1005.0, gamma=1.4, Pr=0.7) = begin
    coeffs = (nu=nu, cp=cp, gamma=gamma, Pr=Pr)
    ARG = typeof(coeffs)
    Fluid{SupersonicFlow,ARG}(coeffs)
end

(fluid::Fluid{SupersonicFlow, ARG})(mesh) where ARG = begin
    coeffs = fluid.args
    (; nu, cp, gamma, Pr) = coeffs
    cp = ConstantScalar(cp)
    gamma = ConstantScalar(gamma)
    Pr = ConstantScalar(Pr)
    R = ConstantScalar(cp.values*(1.0 - (1.0/gamma.values)))

    nu = ConstantScalar(nu)
    rho = ScalarField(mesh)
    nuf = nu
    rhof = FaceScalarField(mesh)
    SupersonicFlow(nu, rho, nuf, rhof, cp, gamma, Pr, R)
end

# the dimensions of the flow's fields, declared by the legacy flow until flow is a component (7b): a
# density-based flow solves the pressure and the mass flux, a constant-density one their kinematic forms; VOF
# carries the volume flux
flow_units(::Nothing) = (;)
flow_units(::AbstractIncompressible) = (U=SI.velocity, Uf=SI.velocity, p=SI.kinematic_pressure, pf=SI.kinematic_pressure,
    mdotf=SI.volume_flux)
flow_units(::AbstractCompressible) = (U=SI.velocity, Uf=SI.velocity, p=SI.pressure, pf=SI.pressure, mdotf=SI.mass_flux)
flow_units(::SupersonicFlow) = (U=SI.velocity, Uf=SI.velocity, p=SI.pressure, pf=SI.pressure, mdotf=SI.mass_flux,
    rho=SI.density)
flow_units(::AbstractMultiphase) = (U=SI.velocity, Uf=SI.velocity, p=SI.pressure, pf=SI.pressure, mdotf=SI.volume_flux,
    p_rgh=SI.pressure, rho=SI.density, alpha=SI.dimensionless)

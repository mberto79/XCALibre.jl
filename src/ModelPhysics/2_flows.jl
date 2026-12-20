export AbstractFlow, AbstractIncompressible, AbstractCompressible, AbstractMultiphase
export Incompressible, WeaklyCompressible, Compressible, VOF, DriftFlux, EFM

"""
    AbstractFlow <: AbstractModel

Supertype of the flow part of `Physics(flow=...)`: the equations of motion an algorithm is built on. A flow
declares its fields (`U`, `p`, `mdotf`, ...) with `fields`, as a model does, and answers `compressible(flow)`.
"""
abstract type AbstractFlow <: AbstractModel end
abstract type AbstractIncompressible <: AbstractFlow end
abstract type AbstractCompressible <: AbstractFlow end
abstract type AbstractMultiphase <: AbstractFlow end

"""
    Incompressible()

Constant-density flow: kinematic pressure, volume flux. Needs a `Newtonian` material.
"""
struct Incompressible <: AbstractIncompressible end

"""
    WeaklyCompressible()

Flow whose density follows the temperature only (an ideal gas at a reference pressure). Needs `IdealGas`.
"""
struct WeaklyCompressible <: AbstractCompressible end

"""
    Compressible()

Flow whose density follows the pressure and the temperature (`IdealGas`): mass flux, static pressure.
"""
struct Compressible <: AbstractCompressible end

"""
    VOF(; gravity)

Two immiscible phases with one velocity, the interface captured by the volume fraction `alpha` of the first
phase of the `TwoPhaseMixture`; solves `p_rgh`, the pressure without the hydrostatic part, with gravity
`gravity` (a 3-vector).
"""
struct VOF{G} <: AbstractMultiphase
    gravity::G
end
function VOF(; gravity=nothing, sigma=nothing, cAlpha=nothing)
    sigma === cAlpha === nothing || throw(ArgumentError("VOF takes `gravity` only: give `sigma` to `TwoPhaseMixture` " *
        "and `cAlpha` to `VOFPISO` (0.7 `VOF(sigma, cAlpha)`; see docs/src/migration_0.8.md)"))
    gravity === nothing && throw(ArgumentError("VOF needs `gravity`, a 3-vector"))
    VOF(SVector{3}(float.(gravity)))
end
units(::Type{<:VOF}) = (gravity=SI.acceleration,)

"""
    DriftFlux(; diameter=1e-3, gravity)

Two phases with one mixture velocity and the slip of the dispersed phase (second of the `TwoPhaseMixture`)
from its particle or bubble `diameter`; solves `p_rgh` with gravity `gravity`.
"""
struct DriftFlux{T,G} <: AbstractMultiphase
    diameter::T
    gravity::G
end
DriftFlux(; diameter=InSI(1e-3), gravity) = DriftFlux(diameter, SVector{3}(float.(gravity)))
units(::Type{<:DriftFlux}) = (diameter=SI.distance, gravity=SI.acceleration)

"""
    EFM(; sigma, beta, theta_m, gravity, h_crit=1e-10, h_floor=1e-15, capillary_dt=Inf, wetting_mode="hard")

A thin liquid film on a surface: owns the film velocity `U` and its height `h`. `sigma` surface tension,
`beta` and `theta_m` the contact-line model, `wetting_mode` one of "hard", "smooth", "allwet".
"""
struct EFM{S,H,L,B,A,G,C,W} <: AbstractFlow
    sigma::S
    h_crit::H
    h_floor::L
    beta::B
    theta_m::A
    gravity::G
    capillary_dt::C
    wetting_mode::W
end
EFM(; sigma, beta, theta_m, gravity, h_crit=InSI(1e-10), h_floor=InSI(1e-15), capillary_dt=InSI(Inf), wetting_mode="hard") =
    EFM(float(sigma), h_crit, h_floor, float(beta), float(theta_m), SVector{3}(float.(gravity)), capillary_dt,
        _efm_wetting_mode(wetting_mode))
units(::Type{<:EFM}) = (sigma=SI.surface_tension, h_crit=SI.distance, h_floor=SI.distance, gravity=SI.acceleration,
    capillary_dt=SI.time)

_efm_wetting_mode(::Val{mode}) where mode = _efm_wetting_mode(mode)
_efm_wetting_mode(mode::Symbol) = _efm_wetting_mode(String(mode))
function _efm_wetting_mode(mode::AbstractString)
    m = lowercase(strip(mode))
    m == "hard" && return Val(:hard)
    m ∈ ("smooth", "smoothed") && return Val(:smooth)
    m == "allwet" && return Val(:allwet)
    throw(ArgumentError("wetting_mode must be \"hard\", \"smooth\", \"smoothed\", or \"allwet\"; got $(repr(mode))"))
end

"""
    compressible(flow)

Whether the flow model has a density from an equation of state, which sets the form of the energy equation.
"""
compressible(flow) = false
compressible(::AbstractCompressible) = true
compressible(d::Declared) = compressible(d.params)

_declare(f::AbstractFlow, mesh) = prime!(Declared(f, mesh))

# the solved variable of the pressure equation, which takes the `continuity` sources (∇·U = S, ∇·(ρU) = S)
continuity_variable(::Union{AbstractIncompressible,AbstractCompressible}) = :p
continuity_variable(::AbstractMultiphase) = :p_rgh
continuity_variable(flow) = nothing

# the density the momentum equation carries (ρU), by registry name; `nothing` for a kinematic one (U, p/ρ)
momentum_density(::Union{AbstractCompressible,AbstractMultiphase}) = :rho
momentum_density(flow) = nothing

# what the face-flux ddt correction of the momentum equation reads beyond U; `nothing`: no correction
ddt_correction(::AbstractIncompressible, m) = (;)
ddt_correction(::AbstractCompressible, m) = (; face_density=m.material.rhof)
ddt_correction(::AbstractMultiphase, m) = (; volume_flux=m.flow.mdotf)
ddt_correction(flow, m) = nothing

# NEW SECTION: declared fields

_pressure(::AbstractIncompressible) = SI.kinematic_pressure
_pressure(::AbstractFlow) = SI.pressure
_flux(::Union{AbstractIncompressible,AbstractMultiphase,EFM}) = SI.volume_flux
_flux(::AbstractFlow) = SI.mass_flux

fields(f::Union{AbstractIncompressible,AbstractCompressible}) = _pressure_based_fields(_pressure(f), _flux(f))
_pressure_based_fields(p, flux) = (U=FieldSpec(VectorField; units=SI.velocity), p=FieldSpec(ScalarField; units=p),
    Uf=work_field(FaceVectorField; units=SI.velocity), pf=work_field(FaceScalarField; units=p),
    mdotf=work_field(FaceScalarField; units=flux))
fields(f::AbstractMultiphase) = (_pressure_based_fields(_pressure(f), _flux(f))...,
    alpha=FieldSpec(ScalarField; units=SI.dimensionless), alphaf=work_field(FaceScalarField),
    p_rgh=FieldSpec(ScalarField; units=SI.pressure), p_rghf=work_field(FaceScalarField; units=SI.pressure),
    gh=work_field(ScalarField), ghf=work_field(FaceScalarField))
fields(::EFM) = (U=FieldSpec(VectorField; units=SI.velocity), h=FieldSpec(ScalarField; units=SI.distance),
    Uf=work_field(FaceVectorField; units=SI.velocity), hf=work_field(FaceScalarField; units=SI.distance),
    mdotf=work_field(FaceScalarField; units=SI.volume_flux))

# a flux not yet computed (no run has stored one): what a continued run checks
prime!(d::Declared{<:AbstractFlow}) = (hasproperty(d, :mdotf) && fill!(d.mdotf.values, NaN); d)

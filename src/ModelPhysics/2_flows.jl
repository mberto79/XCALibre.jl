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
# without gravity: the 0.7 multiphase model `VOF(sigma=..., cAlpha=...)` (removed in 0.8.0)
VOF(; gravity=nothing, sigma=0.0, cAlpha=1.0) = gravity === nothing ? LegacyVOF(sigma, cAlpha) : VOF(SVector{3}(gravity))

"""
    DriftFlux(; diameter=1e-3, gravity)

Two phases with one mixture velocity and the slip of the dispersed phase (second of the `TwoPhaseMixture`)
from its particle or bubble `diameter`; solves `p_rgh` with gravity `gravity`.
"""
struct DriftFlux{T,G} <: AbstractMultiphase
    diameter::T
    gravity::G
end
DriftFlux(; diameter=1e-3, gravity) = DriftFlux(diameter, SVector{3}(gravity))

"""
    EFM(; sigma, beta, theta_m, gravity, h_crit=1e-10, h_floor=1e-15, capillary_dt=Inf, wetting_mode="hard")

A thin liquid film on a surface: owns the film velocity `U` and its height `h`. `sigma` surface tension,
`beta` and `theta_m` the contact-line model, `wetting_mode` one of "hard", "smooth", "allwet".
"""
struct EFM{T,G,W} <: AbstractFlow
    sigma::T
    h_crit::T
    h_floor::T
    beta::T
    theta_m::T
    gravity::G
    capillary_dt::T
    wetting_mode::W
end
EFM(; sigma, beta, theta_m, gravity, h_crit=1e-10, h_floor=1e-15, capillary_dt=Inf, wetting_mode="hard") =
    EFM(promote(sigma, h_crit, h_floor, beta, theta_m)..., SVector{3}(gravity), oftype(float(sigma), capillary_dt),
        _efm_wetting_mode(wetting_mode))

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

# NEW SECTION: declared fields

const _FLUX = (solved=false, output=false, predicted=false)
_pressure(::AbstractIncompressible) = SI.kinematic_pressure
_pressure(::AbstractFlow) = SI.pressure
_flux(::Union{AbstractIncompressible,AbstractMultiphase,EFM}) = SI.volume_flux
_flux(::AbstractFlow) = SI.mass_flux

# Umdot and pmdot hold the U and p of the stored flux of a continued run (removed with the 0.7 `run!`)
fields(f::Union{AbstractIncompressible,AbstractCompressible}) = (
    U=FieldSpec(VectorField; units=SI.velocity), p=FieldSpec(ScalarField; units=_pressure(f)),
    Uf=FieldSpec(FaceVectorField; units=SI.velocity, _FLUX...), pf=FieldSpec(FaceScalarField; units=_pressure(f), _FLUX...),
    mdotf=FieldSpec(FaceScalarField; units=_flux(f), _FLUX...),
    Umdot=FieldSpec(VectorField; _FLUX...), pmdot=FieldSpec(ScalarField; _FLUX...))
fields(f::AbstractMultiphase) = (
    U=FieldSpec(VectorField; units=SI.velocity), p=FieldSpec(ScalarField; units=SI.pressure),
    Uf=FieldSpec(FaceVectorField; units=SI.velocity, _FLUX...), pf=FieldSpec(FaceScalarField; units=SI.pressure, _FLUX...),
    mdotf=FieldSpec(FaceScalarField; units=SI.volume_flux, _FLUX...),
    Umdot=FieldSpec(VectorField; _FLUX...), pmdot=FieldSpec(ScalarField; _FLUX...),
    alpha=FieldSpec(ScalarField; units=SI.dimensionless), alphaf=FieldSpec(FaceScalarField; _FLUX...),
    p_rgh=FieldSpec(ScalarField; units=SI.pressure), p_rghf=FieldSpec(FaceScalarField; units=SI.pressure, _FLUX...),
    gh=FieldSpec(ScalarField; _FLUX...), ghf=FieldSpec(FaceScalarField; _FLUX...))
fields(::EFM) = (U=FieldSpec(VectorField; units=SI.velocity), h=FieldSpec(ScalarField; units=SI.distance),
    Uf=FieldSpec(FaceVectorField; units=SI.velocity, _FLUX...), hf=FieldSpec(FaceScalarField; units=SI.distance, _FLUX...))

# a flux not yet computed (no run has stored one): what a continued run checks
prime!(d::Declared{<:AbstractFlow}) = (hasproperty(d, :mdotf) && fill!(d.mdotf.values, NaN); d)

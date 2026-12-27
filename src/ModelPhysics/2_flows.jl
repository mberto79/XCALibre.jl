export AbstractFlow, AbstractIncompressible, AbstractCompressible, AbstractMultiphase
export Incompressible, WeaklyCompressible, Compressible, VOF, DriftFlux, EFM, PrescribedMotion, RigidRotation, carrier, transport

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

Flow whose density follows the pressure and the temperature (`IdealGas`): mass flux, static pressure. The pressure
equation of a pressure-based algorithm convects `p`: from Mach numbers of about 0.7, give `p` a scheme with
`divergence=Upwind()`.
"""
struct Compressible <: AbstractCompressible end

# whether the mass flux changes with the pressure, so that the pressure equation convects p
pressure_convected(flow) = false
pressure_convected(::Compressible) = true

"""
    VOF(; gravity)

Two immiscible phases with one velocity, the interface captured by the volume fraction `alpha` of the
`tracked` phase of the `TwoPhaseMixture`; solves `p_rgh`, the pressure without the hydrostatic part, with gravity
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

Two phases with one mixture velocity and the slip of the dispersed phase (the one the `TwoPhaseMixture` does not track)
from its particle or bubble `diameter`; solves `p_rgh` with gravity `gravity`.
"""
struct DriftFlux{T,G} <: AbstractMultiphase
    diameter::T
    gravity::G
end
DriftFlux(; diameter=InSI(1e-3), gravity) = DriftFlux(diameter, SVector{3}(float.(gravity)))
units(::Type{<:DriftFlux}) = (diameter=SI.distance, gravity=SI.acceleration)

"""
    EFM(; sigma, beta, theta_m, gravity, h_crit=1e-10, wetting_mode="hard")

A thin liquid film on a surface: owns the film velocity `U` and its height `h`. `sigma` surface tension,
`beta` and `theta_m` the contact-line model, `wetting_mode` one of "hard", "smooth", "allwet".
"""
struct EFM{S,H,B,A,G,W} <: AbstractFlow
    sigma::S
    h_crit::H
    beta::B
    theta_m::A
    gravity::G
    wetting_mode::W
end
EFM(; sigma, beta, theta_m, gravity, h_crit=InSI(1e-10), wetting_mode="hard") =
    EFM(float(sigma), h_crit, float(beta), float(theta_m), SVector{3}(float.(gravity)), _efm_wetting_mode(wetting_mode))
units(::Type{<:EFM}) = (sigma=SI.surface_tension, h_crit=SI.distance, gravity=SI.acceleration)

"""
    RigidRotation(omega, axis; origin=(0, 0, 0))

Rotation at `omega` (rad/s) about `axis` through `origin`: the velocity `Ω × (x - origin)`, `Ω = omega axis/|axis|`.
"""
struct RigidRotation{W,A,O}
    omega::W
    axis::A
    origin::O
end
RigidRotation(omega, axis; origin=(0, 0, 0)) = RigidRotation(omega, axis, origin)
units(::Type{<:RigidRotation}) = (omega=SI.frequency, axis=SI.dimensionless, origin=SI.distance)

# a rotation in precision T: Ω and the origin; f(x) is the velocity Ω × (x - origin) at x
struct Frame{V}
    Ω::V
    origin::V
end
Frame(r::RigidRotation, T) = Frame(SVector{3,T}(r.omega*normalize(SVector{3}(float.(r.axis)))), SVector{3,T}(r.origin))
@inline (f::Frame)(x) = f.Ω × (x - f.origin)

"""
    PrescribedMotion(motion)

A body moving with the velocity `motion` (`RigidRotation(omega, axis; origin)`), solving nothing: owns `U` and the
volume flux `mdotf`, by which `Conduction()` convects `T`. It proposes no algorithm (a solid gets `HeatConduction()`).
"""
struct PrescribedMotion{M} <: AbstractFlow
    motion::M
end
fields(::PrescribedMotion) = (U=FieldSpec(VectorField; units=SI.velocity, solved=false, predicted=false),
    mdotf=work_field(FaceScalarField; units=SI.volume_flux))
# U and its flux at the cell and face centres, again after the mesh moves
function setup(f::PrescribedMotion, state)
    (; region, U, mdotf) = state
    u = Frame(f.motion, value_type(mesh(region)))
    on_geometry!(region, () -> (m = mesh(region); initialise!(m, U, (x, y, z) -> u(SVector(x, y, z))); face_flux!(mdotf, m, u)))
    (;)
end
update!(::Bound{<:PrescribedMotion}) = nothing
_turbulence(::Nothing, ::PrescribedMotion) = nothing # a moving body has no closure

"""
    prescribed(flow)

Whether no algorithm solves `flow`: it sets its own fields as a model of the region (`PrescribedMotion`).
"""
prescribed(flow) = false
prescribed(::PrescribedMotion) = true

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

"""
    carrier(region)

The density and the face flux that carry a quantity per unit mass through `region`, `(; rho, rhof, flux)` with
∂ρ/∂t + ∇⋅F = 0: unit density and the volume flux of an `Incompressible()` flow, else ρ (cells and faces) and the mass flux.
"""
carrier(r::Region) = carrier(ModelFramework.params(r.models.flow), r.models)
carrier(::AbstractIncompressible, m) = (one = ConstantScalar(Base.one(value_type(m.domain))); (; rho=one, rhof=one, flux=m.flow.mdotf))
carrier(::AbstractCompressible, m) = (; m.material.rho, m.material.rhof, flux=m.flow.mdotf)
carrier(::AbstractMultiphase, m) = (; m.material.rho, m.material.rhof, flux=m.flow.rhoPhi)
carrier(::PrescribedMotion, m) = carrier(Incompressible(), m)
carrier(::Nothing, m) = throw(ArgumentError("nothing carries a quantity here: give the physics a `flow`"))
carrier(flow, m) = throw(ArgumentError("a $(nameof(typeof(flow))) flow has no density and mass flux per volume to carry a quantity with"))

# the density that makes the flux of the pressure equation a mass flux: that of a mixture, whose flux is of volume. The
# `rhoPhi` of its momentum is that of the α transport, made before the pressure corrects the volume flux
flux_density(::AbstractMultiphase, m) = m.material.rhof
flux_density(flow, m) = ConstantScalar(one(value_type(m.domain)))

"""
    transport(region, φ)

The rate and the convection of `φ`, a quantity per unit mass, by the flow of `region`: `Time(ρ, φ) + Divergence(F, φ)` with the
pair of [`carrier`](@ref). The other terms of the equation take the same ρ.
"""
transport(r::Region, φ) = (c = carrier(r); Time(c.rho, φ) + Divergence(c.flux, φ))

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
    rhoPhi=work_field(FaceScalarField; units=SI.mass_flux), gh=work_field(ScalarField), ghf=work_field(FaceScalarField))
fields(::EFM) = (U=FieldSpec(VectorField; units=SI.velocity), h=FieldSpec(ScalarField; units=SI.distance),
    Uf=work_field(FaceVectorField; units=SI.velocity), hf=work_field(FaceScalarField; units=SI.distance),
    mdotf=work_field(FaceScalarField; units=SI.volume_flux))

# a flux not yet computed (no run has stored one): what a continued run checks
prime!(d::Declared{<:AbstractFlow}) = (hasproperty(d, :mdotf) && fill!(d.mdotf.values, NaN); d)

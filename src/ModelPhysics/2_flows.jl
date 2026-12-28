export AbstractFlow, AbstractIncompressible, AbstractCompressible, AbstractMultiphase
export Incompressible, WeaklyCompressible, Compressible, VOF, DriftFlux, EFM, PrescribedMotion, RigidRotation

"""
    AbstractFlow <: AbstractModel

Supertype of the flow part of `Physics(flow=...)`: the equations of motion an algorithm is built on. A flow
declares its fields (`U`, `p`, `phif`, ...) with `fields`, as a model does, and answers `compressible(flow)`.
"""
abstract type AbstractFlow <: AbstractModel end
abstract type AbstractIncompressible <: AbstractFlow end
abstract type AbstractCompressible <: AbstractFlow end
abstract type AbstractMultiphase <: AbstractFlow end

"""
    Incompressible(; gravity=nothing)

Constant-density flow: kinematic pressure, volume flux. Needs a `Newtonian` material. With `gravity`, a 3-vector, and an
energy model the fluid is buoyant (Boussinesq): the force per unit mass is `β(Tref - T) g`, `β` that of the material and `Tref` of
the energy model, and `p` is the pressure less its hydrostatic part at `Tref`.
"""
struct Incompressible{G} <: AbstractIncompressible
    gravity::G
end
Incompressible(; gravity=nothing) = Incompressible(_gravity(gravity))
_gravity(::Nothing) = nothing
_gravity(g) = SVector{3}(float.(g))

"""
    WeaklyCompressible(; gravity=nothing)

Flow whose density follows the temperature only (an ideal gas at a reference pressure). Needs `IdealGas`. `gravity`: as in
[`Compressible`](@ref).
"""
struct WeaklyCompressible{G} <: AbstractCompressible
    gravity::G
end
WeaklyCompressible(; gravity=nothing) = WeaklyCompressible(_gravity(gravity))

"""
    Compressible(; gravity=nothing)

Flow whose density follows the pressure and the temperature (`IdealGas`): mass flux, static pressure. The pressure
equation of a pressure-based algorithm convects `p`: from Mach numbers of about 0.7, give `p` a scheme with
`divergence=Upwind()`. `gravity`, a 3-vector, adds the weight `ρ g`, balanced with the static pressure `p` on the faces: an outlet
of some height takes a hydrostatic `p`, `DirichletFunction(:outlet, (x, t, i) -> p0 - ρ0*9.81*x[2])`.
"""
struct Compressible{G} <: AbstractCompressible
    gravity::G
end
Compressible(; gravity=nothing) = Compressible(_gravity(gravity))
units(::Type{<:Union{Incompressible,WeaklyCompressible,Compressible}}) = (gravity=SI.acceleration,)
# the acceleration that weighs the fluid of a pressure-based or density-based flow, or `nothing`
gravity(flow) = nothing
gravity(flow::Union{Incompressible,WeaklyCompressible,Compressible}) = flow.gravity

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
    VOF(_gravity(gravity))
end
units(::Type{<:VOF}) = (gravity=SI.acceleration,)

"""
    DriftFlux(; diameter=1e-3, gravity, Sc_t=0.7, alpha_min=1e-3)

Two phases with one mixture velocity and the slip of the dispersed phase (the one the `TwoPhaseMixture` does not track)
from its particle or bubble `diameter`: it relaxes, in the response time of the grain, to the velocity at which the drag of
Schiller and Naumann balances its buoyancy. Solves `p_rgh` with gravity `gravity`. `Sc_t`: the turbulent Schmidt number of the
dispersion; `alpha_min`: the least fraction of the continuous phase the slip divides by. For phases with a surface between
them use [`VOF`](@ref).
"""
struct DriftFlux{T,G,S} <: AbstractMultiphase
    diameter::T
    gravity::G
    Sc_t::S
    alpha_min::S
end
DriftFlux(; diameter=InSI(1e-3), gravity, Sc_t=0.7, alpha_min=1e-3) = DriftFlux(diameter, _gravity(gravity), promote(Sc_t, alpha_min)...)
units(::Type{<:DriftFlux}) = (diameter=SI.distance, gravity=SI.acceleration)

"""
    EFM(; sigma, beta, theta_m, gravity, h_crit=1e-10, wetting_mode="hard", wall_motion=nothing)

A thin liquid film on a surface: owns the film velocity `U`, the mean over its depth, and its height `h`. `sigma` surface tension,
`beta` and `theta_m` the contact-line model, `wetting_mode` one of "hard", "smooth", "allwet". `wall_motion`: that of the surface,
a velocity vector or a [`RigidRotation`](@ref). The mesh is a 2D mesh, whose normal is turned against gravity, or the
[`surface_mesh`](@ref) of a 3D one. With `turbulence=FilmTurbulence()` the film is turbulent where its Reynolds number is high;
`energy=FilmEnergy(...)` gives it a temperature. A gas flows over it through an `Interface` with the law [`FilmSurface`](@ref),
which sets the shear `tau_gas` and the pressure `p_gas` on the film.
"""
struct EFM{S,H,B,A,G,W,M} <: AbstractFlow
    sigma::S
    h_crit::H
    beta::B
    theta_m::A
    gravity::G
    wetting_mode::W
    wall_motion::M
end
EFM(; sigma, beta, theta_m, gravity, h_crit=InSI(1e-10), wetting_mode="hard", wall_motion=nothing) =
    EFM(float(sigma), h_crit, float(beta), float(theta_m), _gravity(gravity), _efm_wetting_mode(wetting_mode), wall_motion)
units(::Type{<:EFM}) = (sigma=SI.surface_tension, h_crit=SI.distance, gravity=SI.acceleration, wall_motion=SI.velocity)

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
volume flux `phif`, by which `Conduction()` convects `T`. It proposes no algorithm (a solid gets `HeatConduction()`).
"""
struct PrescribedMotion{M} <: AbstractFlow
    motion::M
end
fields(::PrescribedMotion) = (U=FieldSpec(VectorField; units=SI.velocity, solved=false, predicted=false),
    phif=work_field(FaceScalarField; units=SI.volume_flux))
# U and its flux at the cell and face centres, again after the mesh moves
function setup(f::PrescribedMotion, state)
    (; region, U, phif) = state
    u = Frame(f.motion, value_type(mesh(region)))
    on_geometry!(region, () -> (m = mesh(region); initialise!(m, U, (x, y, z) -> u(SVector(x, y, z))); face_flux!(phif, m, u)))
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

# the face flux continuity constrains, by registry name, which the flow stores: of volume at constant density and in a mixture
conserved_flux(::AbstractCompressible) = :mdotf
conserved_flux(flow) = :phif

# the flux of mass (of volume at constant density) after the pressure corrected it, and its units: `mdotf` of a mixture is that of the
# transport of its phases, made before
mass_flux(m::Physics, r::Region) = mass_flux(ModelFramework.params(m.flow), r)
mass_flux(flow::AbstractFlow, r::Region) = lookup(r, conserved_flux(flow))
mass_flux(::AbstractMultiphase, r::Region) = (ρf = lookup(r, :rhof); ϕ = lookup(r, :phif); @field ρf*ϕ)
mass_flux(::EFM, r::Region) = lookup(r, :film_flux)
mass_flux_units(flow, r) = field_units(r, conserved_flux(flow))
mass_flux_units(::AbstractMultiphase, r) = SI.mass_flux

# the volume flux `phif` and the mass flux `mdotf` of a region, the one its flow does not store as an expression of the other
face_fluxes(flow, material) = (;)
face_fluxes((; phif)::Declared{<:Union{AbstractIncompressible,EFM}}, material) = (mdotf=@field(material.rhof*phif),)
face_fluxes((; mdotf)::Declared{<:AbstractCompressible}, material) = (phif=@field(mdotf/material.rhof),)
flux_field(name) = work_field(FaceScalarField; units=(phif=SI.volume_flux, mdotf=SI.mass_flux)[name])

# NEW SECTION: declared fields

_pressure(::AbstractIncompressible) = SI.kinematic_pressure
_pressure(::AbstractFlow) = SI.pressure
_flux(names...) = NamedTuple{names}(map(flux_field, names))

fields(f::Union{AbstractIncompressible,AbstractCompressible}) = (; _pressure_based_fields(_pressure(f))..., _flux(conserved_flux(f))...)
_pressure_based_fields(p) = (U=FieldSpec(VectorField; units=SI.velocity), p=FieldSpec(ScalarField; units=p),
    Uf=face_values(FaceVectorField, :U; units=SI.velocity), pf=face_values(FaceScalarField, :p; units=p))
fields(f::AbstractMultiphase) = (_pressure_based_fields(_pressure(f))..., _flux(:phif, :mdotf)...,
    alpha=FieldSpec(ScalarField; units=SI.dimensionless), alphaf=work_field(FaceScalarField),
    p_rgh=FieldSpec(ScalarField; units=SI.pressure), p_rghf=face_values(FaceScalarField, :p_rgh; units=SI.pressure))
fields(::EFM) = (U=FieldSpec(VectorField; units=SI.velocity), h=FieldSpec(ScalarField; units=SI.distance),
    Uf=face_values(FaceVectorField, :U; units=SI.velocity), hf=face_values(FaceScalarField, :h; units=SI.distance), _flux(:phif)...,
    film_flux=work_field(FaceScalarField; restart=true), wall_velocity=work_field(VectorField; units=SI.velocity), # h U⋅S; that of the surface
    tau_gas=work_field(VectorField; units=SI.pressure, restart=true), p_gas=work_field(ScalarField; units=SI.pressure, restart=true))

# a flux not yet computed (no run has stored one): what a continued run checks
prime!(d::Declared{<:AbstractFlow}) = (fill!(getproperty(d, conserved_flux(d.params)).values, NaN); d)

export AbstractMaterial, Newtonian, Melting, IdealGas, ConductingSolid, TwoPhaseMixture, PrandtlNumber
export Orthotropic, Cartesian, Cylindrical, face_conductivity

"""
    AbstractMaterial <: AbstractModel

Supertype of materials: what the substance is. A material owns every property (`rho`, `nu`, `cp`, ... and their
face values) and updates the ones that vary (`update!`); flow, energy and turbulence models read them by name.
Pointwise it answers `density(m, p, T)`, `psi(m, T)`, `enthalpy(m, T)`, `temperature(m, h)`,
`specific_heat(m, T)` and `sound_speed(m, p, T)` where they apply; `XCALibre.Testing.test_material` checks them.
"""
abstract type AbstractMaterial <: AbstractModel end

# NEW SECTION: materials

"""
    Newtonian(; nu or mu, rho=1.0, cp=nothing, kappa=nothing, beta=nothing, melting=nothing)

A Newtonian fluid of constant kinematic viscosity `nu`, or dynamic viscosity `mu`, and density `rho`. With an energy equation it
has the specific heat `cp` and the conductivity `kappa`, and in an `Incompressible(gravity=...)` flow the thermal expansion
coefficient `beta` (1/K). In a phase of a `TwoPhaseMixture`, `mu`, `cp` and `kappa` may be laws of `T`, and the phase may melt
(`melting=Melting(...)`).
"""
struct Newtonian{N,M,R,C,K,B,L} <: AbstractMaterial
    nu::N
    mu::M
    rho::R
    cp::C
    kappa::K
    beta::B
    melting::L
end
function Newtonian(; nu=nothing, mu=nothing, rho=InSI(1.0), cp=nothing, kappa=nothing, beta=nothing, melting=nothing)
    (nu === nothing) == (mu === nothing) && throw(ArgumentError("Newtonian takes one of `nu` and `mu`"))
    any(x -> x isa AbstractLaw, (nu, rho)) && throw(ArgumentError(
        "Newtonian takes a constant density and `nu`: give a viscosity that varies as a law `mu`"))
    Newtonian(map(_float, (nu, mu, rho, cp, kappa, beta))..., melting)
end

"""
    Melting(; T_solidus, T_liquidus, L)

The melting of a phase, which takes up the latent heat `L` between `T_solidus` and `T_liquidus`: its liquid fraction rises
linearly from 0 to 1. A pure substance takes a narrow range about its melting temperature.
"""
struct Melting{T,H}
    T_solidus::T
    T_liquidus::T
    L::H
end
function Melting(; T_solidus, T_liquidus, L)
    T_solidus < T_liquidus || throw(ArgumentError("Melting takes T_solidus < T_liquidus: for a pure substance, a narrow " *
        "range about its melting temperature"))
    Melting(promote(_float(T_solidus), _float(T_liquidus))..., _float(L))
end
units(::Type{<:Melting}) = (T_solidus=SI.temperature, T_liquidus=SI.temperature, L=SI.specific_energy)
@inline _melting_range(m, T) = (oftype(T, m.T_solidus), oftype(T, m.T_liquidus))
@inline liquid_fraction(m::Melting, T) = ((Ts, Tl) = _melting_range(m, T); clamp((T - Ts)/(Tl - Ts), zero(T), one(T)))
kinematic_viscosity(m::Newtonian) = m.nu === nothing ? m.mu/m.rho : m.nu
dynamic_viscosity(m::Newtonian) = m.mu === nothing ? m.nu*m.rho : m.mu

"""
    PrandtlNumber(Pr)

The conductivity of a fluid given by its Prandtl number, kappa = mu cp/Pr.
"""
struct PrandtlNumber{T}
    Pr::T
end

"""
    IdealGas(; cp, gamma or R, nu or mu, kappa=PrandtlNumber(0.7))

An ideal gas, `p = ρRT`: calorically perfect with a constant `cp` and `gamma` (`R = cp(1 - 1/γ)`) or `R`; thermally
perfect with a law `cp = Polynomial(:T, ...)` and the gas constant `R` (`γ = cₚ/(cₚ - R)` in every cell). Its
kinematic viscosity `nu` or dynamic viscosity `mu` (`ν = μ/ρ` in every cell) is a constant or a law of `T`
(`Sutherland(...)`).
"""
struct IdealGas{C,G,R,N,M,K} <: AbstractMaterial
    cp::C
    gamma::G
    R::R
    nu::N
    mu::M
    kappa::K
end
function IdealGas(; cp, gamma=nothing, R=nothing, nu=nothing, mu=nothing, kappa=PrandtlNumber(0.7))
    (nu === nothing) == (mu === nothing) && throw(ArgumentError("IdealGas takes one of `nu` and `mu`"))
    (gamma === nothing) == (R === nothing) && throw(ArgumentError("IdealGas takes one of `gamma` and `R`"))
    cp isa AbstractLaw && gamma !== nothing && throw(ArgumentError(
        "IdealGas with a law of cp takes the gas constant `R`: γ = cp/(cp - R) follows from it"))
    kappa isa PrandtlNumber || throw(ArgumentError("IdealGas takes the conductivity as `kappa = PrandtlNumber(Pr)`"))
    IdealGas(_float(cp), _float(gamma), _float(R), _float(nu), _float(mu), kappa)
end

"""
    Cartesian(e1=(1, 0, 0), e2=(0, 1, 0))

Material axes fixed in space: `e1`, `e2` (orthogonal, normalised here) and `e3 = e1 × e2`.
"""
struct Cartesian{V}
    e1::V
    e2::V
    function Cartesian(e1=(1.0, 0.0, 0.0), e2=(0.0, 1.0, 0.0))
        a, b = normalize(SVector{3}(float.(e1))), normalize(SVector{3}(float.(e2)))
        abs(a⋅b) < sqrt(eps()) || throw(ArgumentError("Cartesian takes orthogonal axes, got e1⋅e2 = $(a⋅b)"))
        new{typeof(a)}(a, b)
    end
end
frame(a::Cartesian, x) = (e1 = oftype(x, a.e1); e2 = oftype(x, a.e2); hcat(e1, e2, e1 × e2))

"""
    Cylindrical(axis, origin=(0, 0, 0))

Material axes of a body of revolution: radial, tangential and `axis` at each point, about the line through `origin`.
"""
struct Cylindrical{A,O}
    axis::A
    origin::O
    Cylindrical(axis, origin=(0, 0, 0)) = (a = normalize(SVector{3}(float.(axis))); o = SVector{3}(float.(origin));
        new{typeof(a),typeof(o)}(a, o))
end
units(::Type{<:Cylindrical}) = (origin=SI.distance,)
function frame(a::Cylindrical, x)
    ez = oftype(x, a.axis)
    er = radial_direction(x - oftype(x, a.origin), ez)
    er = iszero(er) ? normalize(ez × (abs(ez[1]) < oftype(ez[1], 0.9) ? oftype(x, SVector(1, 0, 0)) : oftype(x, SVector(0, 1, 0)))) : er # on the axis
    hcat(er, ez × er, ez)
end

"""
    Orthotropic(kx, ky, kz; axes=Cartesian())

A conductivity with the principal values `kx`, `ky`, `kz` along the material `axes` (`Cartesian(e1, e2)`, or
`Cylindrical(axis, origin)`: radial, tangential, axial), the symmetric tensor `R diag(kx, ky, kz) Rᵀ`.
"""
struct Orthotropic{K,A}
    k::K
    axes::A
end
Orthotropic(kx, ky, kz; axes=Cartesian()) = Orthotropic(SVector{3}(float.((kx, ky, kz))), axes)
units(::Type{<:Orthotropic}) = (k=SI.conductivity,)
(o::Orthotropic)(x) = (R = frame(o.axes, x); R*Diagonal(oftype(x, o.k))*R')

"""
    ConductingSolid(; rho, cp, kappa)

A solid of density `rho`, specific heat `cp` and conductivity `kappa`, each a constant or a law of `T`
(`Polynomial(:T, ...)`, `Tabulated(:T, ...)`, `cryogenic_properties(:aluminium)`); `kappa` may be
`Orthotropic(kx, ky, kz; axes)`.
"""
struct ConductingSolid{T,C,K} <: AbstractMaterial
    rho::T
    cp::C
    kappa::K
end
ConductingSolid(; rho, cp, kappa) = ConductingSolid(rho, cp, kappa)

"""
    TwoPhaseMixture(; tracked, sigma=0.0, phases...)

Two phases, each a material by name, `TwoPhaseMixture(water=Newtonian(...), air=Newtonian(...); tracked=:water, sigma=0.07)`.
`tracked` is the phase whose volume fraction is `alpha` in a `VOF` or `DriftFlux` flow, where the other is the dispersed one;
`sigma` the surface tension of the pair.
"""
struct TwoPhaseMixture{P<:NamedTuple,T} <: AbstractMaterial
    phases::P # the tracked one first
    sigma::T
end
function TwoPhaseMixture(; tracked=nothing, sigma=0.0, phases...)
    length(phases) == 2 || throw(ArgumentError("TwoPhaseMixture takes two phases by name, got $(keys(phases))"))
    all(p -> p isa Newtonian, values(phases)) || throw(ArgumentError(
        "TwoPhaseMixture takes Newtonian phases (of constant density)"))
    count(p -> p.melting !== nothing, values(phases)) == 2 && throw(ArgumentError("TwoPhaseMixture: one of its phases may melt"))
    tracked isa Symbol && haskey(phases, tracked) || throw(ArgumentError("TwoPhaseMixture: give the phase whose volume fraction is `alpha`, " *
        "`tracked = $(join(repr.(keys(phases)), "` or `tracked = "))`"))
    TwoPhaseMixture(merge(NamedTuple{(tracked,)}((phases[tracked],)), NamedTuple(phases)), _float(sigma))
end

# a density that varies is written with the results
_variable_density() = FieldSpec(ScalarField; units=SI.density, solved=false, predicted=false)
# a property given as a constant is a ConstantScalar; a law of the temperature, a field
_law_type(::Real, F) = ConstantScalar
_law_type(::Nothing, F) = ConstantScalar
_law_type(law, F) = F
_law_type(laws::Tuple, F) = all(x -> _law_type(x, F) === ConstantScalar, laws) ? ConstantScalar : F
fields(::Newtonian) = (nu=work_field(ConstantScalar; units=SI.kinematic_viscosity),
    nuf=work_field(ConstantScalar; units=SI.kinematic_viscosity),
    rho=work_field(ConstantScalar; units=SI.density), rhof=work_field(ConstantScalar; units=SI.density))
constants(m::Newtonian) = (nu=kinematic_viscosity(m), nuf=kinematic_viscosity(m), rho=m.rho, rhof=m.rho)
# ν varies with ρ when μ is given
_nu_type(m::IdealGas, F) = m.mu === nothing ? _law_type(m.nu, F) : F
fields(m::IdealGas) = (nu=work_field(_nu_type(m, ScalarField); units=SI.kinematic_viscosity),
    nuf=work_field(_nu_type(m, FaceScalarField); units=SI.kinematic_viscosity),
    rho=_variable_density(), rhof=work_field(FaceScalarField; units=SI.density),
    cp=work_field(_law_type(m.cp, ScalarField); units=SI.specific_heat), gamma=work_field(_law_type(m.cp, ScalarField)),
    gammaf=work_field(_law_type(m.cp, FaceScalarField)), Pr=work_field(ConstantScalar),
    R=work_field(ConstantScalar; units=SI.specific_heat))
constants(m::IdealGas) = merge(_constant(m.mu === nothing ? m.nu : nothing, :nu, :nuf), _constant(m.cp, :cp),
    _constant(m.cp isa Real ? _gamma(m) : nothing, :gamma, :gammaf), (Pr=m.kappa.Pr, R=_R(m)))
fields(m::ConductingSolid) = (_conductivity_fields(m.kappa)...,
    cp=work_field(_law_type(m.cp, ScalarField); units=SI.specific_heat),
    rho=work_field(_law_type(m.rho, ScalarField); units=SI.density),
    rhocp=work_field(_law_type((m.rho, m.cp), ScalarField)), rhocpf=work_field(_law_type((m.rho, m.cp), FaceScalarField)))
constants(m::ConductingSolid) = merge(_constant(m.rho, :rho), _constant(m.kappa isa Orthotropic ? nothing : m.kappa, :kappa, :kappaf), _constant(m.cp, :cp),
    _constant(m.rho isa Real && m.cp isa Real ? m.rho*m.cp : nothing, :rhocp, :rhocpf))
_conductivity_fields(kappa) = (kappa=work_field(_law_type(kappa, ScalarField); units=SI.conductivity),
    kappaf=work_field(_law_type(kappa, FaceScalarField); units=SI.conductivity))
_conductivity_fields(::Orthotropic) = (;) # the tensor is evaluated at the faces where it is read (face_conductivity)
# the constants of a property under its names; none for a law
_constant(c::Real, names...) = NamedTuple{names}(map(_ -> c, names))
_constant(law, names...) = (;)
fields(m::TwoPhaseMixture) = (_mixture_conductivity(m)..., rho=_variable_density(), rhof=work_field(FaceScalarField; units=SI.density),
    nu=work_field(ScalarField; units=SI.kinematic_viscosity), nuf=work_field(FaceScalarField; units=SI.kinematic_viscosity))
_mixture_conductivity(m) = conducts(m) ? (kappa=work_field(ScalarField; units=SI.conductivity),) : (;)
units(::Type{<:Newtonian}) = (nu=SI.kinematic_viscosity, mu=SI.dynamic_viscosity, rho=SI.density, cp=SI.specific_heat,
    kappa=SI.conductivity, beta=SI.thermal_expansion)
units(::Type{<:IdealGas}) = (cp=SI.specific_heat, gamma=SI.dimensionless, R=SI.specific_heat, nu=SI.kinematic_viscosity,
    mu=SI.dynamic_viscosity, kappa=SI.conductivity)
units(::Type{<:ConductingSolid}) = (rho=SI.density, cp=SI.specific_heat, kappa=SI.conductivity)
units(::Type{<:TwoPhaseMixture}) = (sigma=SI.surface_tension,)

# a material reads the fields its laws read
dependencies(m::AbstractMaterial) = _laws_read(m)

update!(m::Bound{<:AbstractMaterial}) = derived!(m)

# the face values of the properties given as laws
setup(m::IdealGas, (; region, nu, nuf, gamma, gammaf)) =
    (nuface=bind!(region, face(nu; buffer=nuf)), gammaface=bind!(region, face(gamma; buffer=gammaf)))
setup(m::ConductingSolid, state) = (; _conductivity_view(m.kappa, state)..., rhocpface=bind!(state.region, face(state.rhocp; buffer=state.rhocpf)))
_conductivity_view(law, (; region, kappa, kappaf)) = (kappaface=bind!(region, face(kappa, Harmonic(); buffer=kappaf)),)
_conductivity_view(::Orthotropic, state) = (;)

derived!(m::Bound{<:IdealGas}) = (_viscosity!(m.params.nu, m.params.mu, m); _heat_capacity!(m.params.cp, m); nothing)
_viscosity!(nu, ::Nothing, m) = (evaluate!(m.nu, nu, m); interpolate!(m.nuface))
# ν = μ/ρ
_viscosity!(::Nothing, mu::Real, m) = (@. m.nu = mu/m.rho; interpolate!(m.nuface))
_viscosity!(::Nothing, mu, m) = (evaluate!(m.nu, mu, m); @. m.nu = m.nu/m.rho; interpolate!(m.nuface))
_heat_capacity!(::Real, m) = nothing
function _heat_capacity!(law, m)
    (; cp, gamma) = m
    R = _R(m.params)
    evaluate!(cp, law, m)
    @. gamma = _gamma(cp, R)
    interpolate!(m.gammaface)
end

# the properties of the solid given as laws of T, with the face conductivity and ρcₚ the conduction equation reads
function derived!(m::Bound{<:ConductingSolid})
    (; rho, cp, kappa) = m.params
    evaluate!(m.rho, rho, m)
    evaluate!(m.cp, cp, m)
    _conductivity!(kappa, m)
    rho isa Real && cp isa Real || (@. m.rhocp = m.rho*m.cp; interpolate!(m.rhocpface))
    nothing
end

# the energy equation solves T after the material reads it
function dependencies(m::TwoPhaseMixture)
    phases = values(m.phases)
    cell, face = _laws_read(map(dynamic_viscosity, phases)), _laws_read(map(p -> p.kappa, phases))
    lags(names) = NamedTuple{names}(map(lagged, names))
    (; alpha=:alpha, alphaf=:alphaf, lags(Tuple(union(cell, face)))..., lags(map(_at_faces, cell))...)
end
_laws_read(properties) = Tuple(unique!(Symbol[n for law ∈ laws(properties) for n ∈ dependencies(law)]))
_at_faces(name) = Symbol(name, :f)
slot(::TwoPhaseMixture) = AfterPhase()

# the fraction of a phase, the first or the second, from that of the first
@inline phase_fraction(first, α) = first ? α : 1 - α
# a property of the phases in the fraction α of the first
@inline blend(a, b, α) = oftype(α, a)*α + oftype(α, b)*(1 - α)
# the mixture of the phases in the fraction α of the first: ρ = ρ₁α + ρ₂(1 - α), ν = (μ₁α + μ₂(1 - α))/ρ
function derived!(m::Bound{<:TwoPhaseMixture})
    phases = values(m.params.phases)
    _mixture!(m.rho, m.nu, m.alpha, phases..., law -> law_inputs(law, m))
    _mixture!(m.rhof, m.nuf, m.alphaf, phases..., law -> law_inputs(law, m, _at_faces))
    conducts(m.params) && blend!(m.kappa, m.alpha, map(p -> p.kappa, phases), m)
    nothing
end
function blend!(f, α, (a, b), m)
    xa, xb = law_inputs(a, m), law_inputs(b, m)
    foreach_cell(i -> f[i] = blend(value_at(a, xa, i), value_at(b, xb, i), α[i]), f)
end
function _mixture!(rho, nu, α, a, b, inputs)
    ρa, ρb, μa, μb = a.rho, b.rho, dynamic_viscosity(a), dynamic_viscosity(b)
    xa, xb = inputs(μa), inputs(μb)
    # one launch for both: the mixture is updated on every pass
    foreach_cell(rho) do i
        rho[i] = blend(ρa, ρb, α[i])
        nu[i] = blend(value_at(μa, xa, i), value_at(μb, xb, i), α[i])/rho[i]
    end
end

_conductivity!(kappa, m) = (evaluate!(m.kappa, kappa, m); interpolate!(m.kappaface))
_conductivity!(::Orthotropic, m) = nothing

"""
    face_conductivity(material, mesh)

κ at the faces, the coefficient of a conduction `Laplacian`: the field `kappaf`, or an `Orthotropic` tensor at the face
centres (`FaceTensor`).
"""
face_conductivity(material, mesh) = _face_conductivity(ModelFramework.params(material).kappa, material, mesh)
_face_conductivity(kappa, m, mesh) = m.kappaf
_face_conductivity(kappa::Orthotropic, m, mesh) = FaceTensor(kappa, mesh.faces)

# NEW SECTION: pointwise answers

_R(m::IdealGas) = m.R === nothing ? m.cp*(1 - 1/m.gamma) : m.R
# γ of a constant cp, and at T
_gamma(cp::Real, R::Real) = cp/(cp - R)
_gamma(m::IdealGas) = m.gamma === nothing ? _gamma(m.cp, m.R) : m.gamma
_gamma(m::IdealGas, T) = m.cp isa Real ? _gamma(m) : _gamma(m.cp(T), _R(m))
# cᵥ = cₚ - R: cₚ/γ for a constant cₚ, a law otherwise
cv(m::IdealGas) = m.cp isa Real ? m.cp/_gamma(m) : m.cp - _R(m)
density(m::IdealGas, p, T) = p/(_R(m)*T)
psi(m::IdealGas, T) = 1/(_R(m)*T)
sound_speed(m::IdealGas, p, T) = sqrt(_gamma(m, T)*_R(m)*T)

# h = ∫cₚ dT from 0 K for a constant cₚ, from 298.15 K for a law (whose fit may not reach 0 K)
const CaloricMaterial = Union{IdealGas,ConductingSolid}
enthalpy(m::CaloricMaterial, T) = integral(m.cp, _reference(m.cp, T), T)
temperature(m::CaloricMaterial, h, guess=300.0) = inverse_integral(m.cp, _reference(m.cp, h), h, oftype(h, guess))
specific_heat(m::CaloricMaterial, T) = oftype(T, value_at(m.cp, (T,), 1))
_reference(::Real, T) = zero(T)
_reference(law, T) = oftype(T, 298.15)

# NEW SECTION: the enthalpy of two phases at one temperature

conducts(m::TwoPhaseMixture) = all(p -> p.kappa !== nothing, values(m.phases))
melting(m::TwoPhaseMixture) = something(map(p -> p.melting, values(m.phases))..., Some(nothing))
melting_phase(m::TwoPhaseMixture) = findfirst(p -> p.melting !== nothing, values(m.phases))

# h of a phase from Tref, its cₚ, and its heat capacity where it melts
@inline enthalpy(m::Newtonian, T, Tref) = integral(m.cp, oftype(T, Tref), T) + _latent_heat(m.melting, T)
@inline specific_heat(m::Newtonian, T) = oftype(T, value_at(m.cp, (T,), 1))
@inline apparent_heat(m::Newtonian, T) = specific_heat(m, T) + _latent_slope(m.melting, T)
@inline _latent_heat(::Nothing, T) = zero(T)
@inline _latent_heat(m, T) = oftype(T, m.L)*liquid_fraction(m, T)
@inline _latent_slope(::Nothing, T) = zero(T)
@inline _latent_slope(m, T) = ((Ts, Tl) = _melting_range(m, T); Ts <= T <= Tl ? oftype(T, m.L)/(Tl - Ts) : zero(T))

# ρq of the mixture for a specific quantity q(phase) of the phases
@inline function _per_volume(q::F, m, α) where F
    a, b = values(m.phases)
    blend(oftype(α, a.rho)*q(a), oftype(α, b.rho)*q(b), α)
end
@inline density(m::TwoPhaseMixture, α) = _per_volume(p -> one(α), m, α)
@inline enthalpy_density(m::TwoPhaseMixture, α, T, Tref) = _per_volume(p -> enthalpy(p, T, Tref), m, α)
@inline heat_capacity(m::TwoPhaseMixture, α, T) = _per_volume(p -> specific_heat(p, T), m, α)
@inline apparent_capacity(m::TwoPhaseMixture, α, T) = _per_volume(p -> apparent_heat(p, T), m, α)
is_linear(m::TwoPhaseMixture) = isnothing(melting(m)) && all(p -> p.cp isa Real, values(m.phases))

# T of the enthalpy ρh of the mixture: below, in and above the melting range the enthalpy is that of a law of the heat capacity
@inline function temperature(m::TwoPhaseMixture, α, ρh, Tref, guess)
    a, b = values(m.phases)
    c = weighted_sum(a.cp, b.cp, oftype(α, a.rho)*α, oftype(α, b.rho)*(1 - α))
    λ = _per_volume(p -> _latent(p.melting, α), m, α)
    _temperature(melting(m), c, λ, ρh, oftype(ρh, Tref), guess)
end
@inline _latent(::Nothing, α) = zero(α)
@inline _latent(m, α) = oftype(α, m.L)
@inline _temperature(::Nothing, c, λ, H, Tref, guess) = inverse_integral(c, Tref, H, guess)
@inline function _temperature(m, c, λ, H, Tref, guess)
    Ts, Tl = _melting_range(m, H)
    Hs, Hl = integral(c, Tref, Ts), integral(c, Tref, Tl) + λ
    H <= Hs && return inverse_integral(c, Tref, H, guess)
    H >= Hl && return inverse_integral(c, Tref, H - λ, guess)
    inverse_integral(c + λ/(Tl - Ts), Ts, H - Hs, clamp(guess, Ts, Tl))
end

# the bound material of an algorithm, whose properties its start reads
material(solver::Bound) = _material(solver.models...)
_material(m::Bound{<:AbstractMaterial}, ms...) = m
_material(m, ms...) = _material(ms...)
_material() = nothing

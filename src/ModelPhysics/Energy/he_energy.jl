export SensibleEnthalpy, InternalEnergy, TotalEnergy
export Compressibility, compressibility!, pressure_compressibility

"""
    SensibleEnthalpy(; Tref, T_limits=nothing, Pr_t=0.85)

Energy as the sensible enthalpy `he = ∫cp dT` from `Tref` (`cp (T - Tref)` for a constant `cp`) of a compressible flow, with the pressure work and the
kinetic-energy terms: owns `he` (solved at `AfterCorrection()`) and `T` (derived), and the face values and
work fields its equation reads. `T_limits = (Tmin, Tmax)` clamps the temperature after each energy solve. `Pr_t` is the
turbulent Prandtl number, the ratio of the eddy viscosity to the eddy diffusivity of heat.
"""
struct SensibleEnthalpy{T,L,P} <: AbstractEnergyModel
    Tref::T
    T_limits::L
    Pr_t::P
end
SensibleEnthalpy(; Tref, T_limits=nothing, Pr_t=0.85) = SensibleEnthalpy(Tref, T_limits, Pr_t)

"""
    InternalEnergy(; Tref, T_limits=nothing, Pr_t=0.85)

Energy as the internal energy `he = ∫cv dT` from `Tref`, `cv = cp - R` (`cv (T - Tref)` for a constant `cp`), with the pressure work `-p ∇·U` and no
kinetic-energy terms: owns `he` (solved at `AfterCorrection()`) and `T` (derived). `T_limits = (Tmin, Tmax)` clamps
the temperature after each energy solve; `Pr_t` is the turbulent Prandtl number.
"""
struct InternalEnergy{T,L,P} <: AbstractEnergyModel
    Tref::T
    T_limits::L
    Pr_t::P
end
InternalEnergy(; Tref, T_limits=nothing, Pr_t=0.85) = InternalEnergy(Tref, T_limits, Pr_t)

const HeEnergy = Union{SensibleEnthalpy,InternalEnergy}
units(::Type{<:HeEnergy}) = (Tref=SI.temperature, T_limits=SI.temperature, Pr_t=SI.dimensionless)

"""
    TotalEnergy(; Pr_t=0.85)

Energy as the total energy `rhoE` of a density-based algorithm (`Godunov()`), which advances `rhoE` and
recovers `T` through the equation of state: owns `rhoE` and `T`, both written by the algorithm, the face values `Tf` and the
conductivity `kappaf`. `Pr_t` is the turbulent Prandtl number.
"""
struct TotalEnergy{P} <: AbstractEnergyModel
    Pr_t::P
end
TotalEnergy(; Pr_t=0.85) = TotalEnergy(Pr_t)
units(::Type{<:TotalEnergy}) = (Pr_t=SI.dimensionless,)

fields(::TotalEnergy) = (rhoE=work_field(ScalarField; units=SI.pressure),
    T=FieldSpec(ScalarField; units=SI.temperature, solved=false, predicted=false), Tf=work_field(FaceScalarField; units=SI.temperature),
    kappaf=work_field(FaceScalarField; units=SI.conductivity))
update!(::Bound{<:TotalEnergy}) = nothing

fields(::SensibleEnthalpy) = (; _he_fields()..., rhoK=FieldSpec(ScalarField; units=SI.pressure, solved=false, output=false))
fields(::InternalEnergy) = _he_fields()
_he_fields() = (he=FieldSpec(ScalarField; units=SI.specific_energy, predicted=false), T=FieldSpec(ScalarField; units=SI.temperature, solved=false, predicted=false),
    hef=work_field(FaceScalarField; units=SI.specific_energy), keff=work_field(FaceScalarField; units=SI.dynamic_viscosity))
dependencies(::Type{<:HeEnergy}) = (:U, :Uf, :p, :rho, :rhof, :mdotf, :mueff, :nuf, :nutf, :gammaf, :Pr)
slot(::HeEnergy) = AfterCorrection()

function setup(m::HeEnergy, state)
    (; region) = state
    gradU = bind!(region, grad(state.U; buffer=state.Uf)) # the viscous work reads its face values
    alphat = eddy_diffusivity(region, state.nutf, state.Pr, m.Pr_t; buffer=state.keff)
    (; energy_terms(m, state, gradU)..., gradU, alphat, gas=ModelFramework.params(region.models.material))
end

# ∂(ρh)/∂t + ∇⋅(ṁh) - ∇⋅(κ∇h) = ∂p/∂t - ∂(ρK)/∂t - ∇⋅(ṁK) + ∇⋅(τ⋅U) + ρU⋅g; ρK has old levels: a midpoint step advances it
# with ρh and p (see advanced!)
function energy_terms(::SensibleEnthalpy, (; he, U, p, rho, rhoK, mdotf, mueff, keff, region), gradU)
    (; schemes, boundaries) = region.numerics
    K, Kf, ∇τU = ScalarField(region), FaceScalarField(region), ScalarField(region)
    ∂p, ∂ρK = map(q -> rate(q; region, result=ScalarField(region)), (p, rhoK))
    ∇ṁK = Div(Kf; mesh=mesh(region))
    ∇H = total_enthalpy_grad(schemes.T, he, K, mesh(region), region, boundaries.he)
    sources = Source(∂p.result) - Source(∂ρK.result) - Source(∇ṁK) + Source(∇τU)
    energy_eqn = Equation(Time(rho, he) + _he_convection(schemes.T.divergence, mdotf, he, ∇H) - Laplacian(keff, he)
        == with_weight(sources, gravity(ModelFramework.params(region.models.flow)), rho, U); region)
    (; energy_eqn, K, Kf, ∇H, ∂p, ∂ρK, ∇ṁK, ∇τU, stress=bind_term(ViscousStress(mueff, U), schemes.U, region, gradU))
end
with_weight(sources, ::Nothing, rho, U) = sources
with_weight(sources, g, rho, U) = sources + Source(weight_power(SVector{3,value_type(U)}(g), rho, U))
weight_power(g, rho, U) = Pointwise((ρ, u) -> ρ*(u⋅g), rho, U)

# ∂(ρe)/∂t + ∇⋅(ṁe) - ∇⋅(κ∇e) = τ:∇U - p∇⋅U
function energy_terms(::InternalEnergy, (; he, p, rho, mdotf, keff, region), gradU)
    τ∇U = ScalarField(region)
    energy_eqn = Equation(Time(rho, he) + Divergence(mdotf, he) - Laplacian(keff, he)
        == Source(τ∇U) - Source(Pointwise((p, G) -> p*tr(G), p, gradU.result)); region)
    (; energy_eqn, τ∇U)
end

# the he equation with the coefficients and sources of the current flow, then T from he
function update!(m::Bound{<:HeEnergy})
    diffusivity!(m)
    refresh!(m.gradU) # of the corrected U
    update_sources!(m.params, m)
    solve!(m.energy_eqn)
    solved!(m)
end
function solved!(m::Bound{<:HeEnergy})
    (; he, params, gas) = m
    isnothing(params.T_limits) || clamp!(he.values, (energy(params, gas, eltype(he.values)(Tl)) for Tl ∈ params.T_limits)...)
    temperature!(m)
    true
end
# T from he, Newton from the current T where cₚ is a law
temperature!(m) = (m.T .= temperature.(Ref(m.params), Ref(m.gas), m.he, m.T); nothing)

# he where it does not yield T: T is what the case gives (initial value, initialise!, a restart holding T only)
function start!(m::Bound{<:HeEnergy})
    (; he, T, gas) = m
    e = m.params
    foreach_cell(he) do i
        temperature(e, gas, he[i], T[i]) == T[i] || (he[i] = energy(e, gas, T[i]))
    end
end

# ρK and T of the state; after a midpoint advance, h from the total energy kept
derived!(m::Bound{<:HeEnergy}) = (kinetic_energy!(m.params, m); temperature!(m))
advanced!(m::Bound{<:HeEnergy}) = (total_energy!(m.params, m); temperature!(m))
kinetic_energy!(::InternalEnergy, m) = nothing
kinetic_energy!(::SensibleEnthalpy, (; rhoK, rho, U)) = @. rhoK = rho*_kinetic(U)
# ρh, ρK and p advanced: K follows the advanced U and h keeps ρ(h + K) - p, so h - RT = s
total_energy!(::InternalEnergy, m) = nothing
function total_energy!(e::SensibleEnthalpy, m)
    (; he, rhoK, rho, U, p, T, gas) = m
    foreach_cell(he) do i
        he[i] = advanced_enthalpy(e, gas, he[i] + (rhoK[i] - rho[i]*_kinetic(U[i]) - p[i])/rho[i], T[i])
    end
    kinetic_energy!(e, m)
end
# with a constant cₚ, h - RT = s is h = γ(s + R·Tref); else T solves e(T) = s + R·Tref, e the internal energy
@inline advanced_enthalpy(e, gas::IdealGas{<:Real}, s, guess) =
    (γ = _gamma(gas); γ*(s + _R(gas)*oftype(γ, e.Tref)))
@inline advanced_enthalpy(e, gas, s, guess) =
    energy(e, gas, temperature(InternalEnergy(; e.Tref), gas, s + _R(gas)*oftype(s, e.Tref), guess))

# the diffusivity of he at the faces, ρ(ν/Pr + α_t) cₚ/c
diffusivity!(m) = nothing
function diffusivity!(m::Bound{<:HeEnergy})
    (; keff, rhof, nuf, Pr, alphat) = m
    eddy_diffusivity!(alphat)
    @. keff = rhof*(nuf/Pr + alphat.result)
    _of_energy!(m.params, m)
end
_of_energy!(::SensibleEnthalpy, m) = nothing
_of_energy!(::InternalEnergy, m) = @. m.keff = m.keff*m.gammaf

function update_sources!(::SensibleEnthalpy, m)
    (; U, rho, mdotf, he, K, Kf, rhoK, energy_eqn, ∇H, ∂p, ∂ρK, ∇ṁK, ∇τU, gradU, stress) = m
    @. K = _kinetic(U)
    # K takes the face interpolation of the he convection term, so h + K is convected by one discrete operator; boundary
    # faces keep K of the boundary velocity
    @. Kf = _kinetic(gradU.buffer)
    kinetic_face!(mesh(m.region), Kf, K, he, ∇H, mdotf, find_term(Divergence, energy_eqn).type.scheme)
    @. Kf *= mdotf
    div!(∇ṁK)
    @. rhoK = rho*K
    foreach(ddt!, (∂ρK, ∂p))
    viscous_work!(∇τU, stress, gradU, mdotf)
end
update_sources!(::InternalEnergy, (; τ∇U, mueff, gradU, region)) =
    viscous_dissipation!(τ∇U, declared_view(region, mueff), gradU) # the momentum's cell μ_eff

# NEW SECTION: thermodynamics of he = ∫c dT from Tref: c = cₚ for the enthalpy, cᵥ for the internal energy

capacity(::SensibleEnthalpy, gas) = gas.cp
capacity(::InternalEnergy, gas) = cv(gas)
@inline energy(e::HeEnergy, gas, T) = integral(capacity(e, gas), oftype(T, e.Tref), T) # Tref in the field precision
@inline temperature(e::HeEnergy, gas, he, guess) = inverse_integral(capacity(e, gas), oftype(he, e.Tref), he, oftype(he, guess))
energy_variable(::HeEnergy) = :he
@inline energy(e, gas, T) = T # of a model that solves T
# ψ = ρ/p of the ideal gas; Newton from `guess` where cₚ is a law
@inline compressibility(e::HeEnergy, gas, he, guess) = _compressibility(capacity(e, gas), e, gas, he, guess)
@inline _compressibility(c::Real, e, gas, he, guess) = c/(_R(gas)*(he + c*oftype(he, e.Tref)))
@inline _compressibility(c, e, gas, he, guess) = 1/(_R(gas)*temperature(e, gas, he, guess))

"""
    EnergyOf(energy, material)

The variable of the energy model `e` at a temperature, `EnergyOf(e, gas)(T)`.
"""
struct EnergyOf{E,M}
    energy::E
    material::M
end
@inline (c::EnergyOf)(T) = energy(c.energy, c.material, T)

"""
    pressure_compressibility(energy, ψ, γ)

∂ρ/∂p of an ideal gas at constant entropy, ψ/γ, what the energy equation solved after the pressure follows, in `h` and in
`e` alike. The `CPISO` pressure equation takes it implicitly, so that one pass gives the speed of sound; with the isothermal ψ
part of the compression would lag a step and second-order schemes amplify sound. An energy model for `CPISO` defines it.
"""
pressure_compressibility(::Union{SensibleEnthalpy,InternalEnergy}, ψ, γ) = ψ/γ

"""
    Compressibility(region, model)

The compressibility `ψ = ρ/p` of the gas of a compressible `model` in the cells, `cell`, and at the faces, `face` (its energy
variable with its boundary values), updated by `compressibility!(ψ)`.
"""
struct Compressibility{C,F,E,M,H,T}
    cell::C
    face::F
    energy::E
    material::M
    heface::H
    Tface::T # the guess for a law of cₚ
end
function Compressibility(region, (; energy, material, domain))
    ψ, ψf = ScalarField(domain), FaceScalarField(domain)
    Compressibility(ψ, ψf, energy, material, bind!(region, face(energy.he; buffer=energy.hef)), bind!(region, face(energy.T; buffer=ψf)))
end
function compressibility!((; cell, face, energy, material, heface, Tface)::Compressibility)
    e, gas = Ref(ModelFramework.params(energy)), Ref(ModelFramework.params(material))
    cell .= compressibility.(e, gas, energy.he, energy.T)
    interpolate!(heface)
    gas[].cp isa Real || interpolate!(Tface)
    face .= compressibility.(e, gas, heface, face)
end

# NEW SECTION: total enthalpy gradient and kinetic-energy face values

# Second-order he with the kinetic flux: h and K are limited as one total enthalpy H = h + K, so that a
# uniform H stays a discrete solution: ∇H = lim(∇h + ∇K), ∇h = ∇H - lim ∇K.
struct TotalEnthalpyGrad{GH,GK,S}
    h::GH # raw gradient of he with its bcs; ∇H - lim ∇K after grad!, read by the he convection term
    K::GK # gradient of K, limited with the he limiter: across connections as h, cell values on other boundary faces
    H::S # h + K, the field the limiter bounds
end

function total_enthalpy_grad(s::Schemes, he, K, mesh, region, bcs)
    isempty(requires(s.divergence)) && return nothing
    rawK = Grad(K; region, mesh, scheme=s.gradient, bcs=())
    ∇K = s.limiter isa NoLimiter ? rawK : Grad(K; region, mesh, scheme=s.gradient, limiter=s.limiter, bcs=(), raw=rawK)
    TotalEnthalpyGrad(Grad(he; region, mesh, scheme=s.gradient, bcs), ∇K, ScalarField(mesh))
end

function grad!(g::TotalEnthalpyGrad)
    grad!(g.h)
    grad!(g.K)
    _limit_total!(g.K.limiter, g)
end

_limit_total!(::NoLimiter, g) = nothing
function _limit_total!(limiter, g)
    ∇h, ∇K, rawK = g.h.result, g.K.result, g.K.raw.result
    @. g.H = g.h.field + g.K.field
    @. ∇h += rawK
    limit!(limiter, g.h, g.H, g.K.work)
    @. ∇h -= ∇K
end

# without the kinetic flux the equation binds and refreshes the gradient of he
_he_convection(scheme, mdotf, he, ::Nothing) = Divergence(mdotf, he)
_he_convection(scheme, mdotf, he, g) = Divergence(scheme, mdotf, he, g.h)

# K between two cells with the face weights of the he matrix; its correction is that of h + K less that of h, so
# h ≫ K cancels no digits of K
kinetic_face!(mesh, Kf, K, he, ::Nothing, mdotf, s) = interior_face_values!(mesh, Kf) do face, f, P, N
    _kinetic_value(s, face, mdotf[f], K, P, N, () -> face_correction(s, face, mdotf[f], CellPair(K, nothing, P, N)))
end
function kinetic_face!(mesh, Kf, K, he, g, mdotf, s)
    grad!(g)
    H, ∇H, ∇h = Pointwise(+, he, K), Pointwise(+, g.h.result, g.K.result), g.h.result
    interior_face_values!(mesh, Kf) do face, f, P, N
        F = mdotf[f]
        _kinetic_value(s, face, F, K, P, N,
            () -> face_correction(s, face, F, CellPair(H, ∇H, P, N)) - face_correction(s, face, F, CellPair(he, ∇h, P, N)))
    end
end
@inline function _kinetic_value(s, face, F, K, P, N, correction)
    wP, wN = face_weights(s, face, F)
    v = wP*K[P] + wN*K[N]
    has_correction(s) ? v + correction() : v
end

# τ:∇U = μ 2 dev(S):dev(S), zero beside a patch that carries no shear stress
function viscous_dissipation!(Phi::ScalarField, mu, gradU)
    G = gradU.result
    foreach_cell(i -> Phi[i] = mu[i]*_devS2(G[i]), Phi)
    zero_patch_cells!(bc -> bc isa Union{Slip,Symmetry}, Phi, mesh(gradU), gradU.bcs)
end

# NEW SECTION: the temperature at a face, from the condition of the energy variable

face_source(m::Physics, name::Symbol) = _face_source(ModelFramework.params(m.energy), m, name)
_face_source(e, m, name) = name, (φf, cell) -> φf
function _face_source(e::HeEnergy, m, name)
    name === :T || return name, (φf, cell) -> φf
    gas, T = ModelFramework.params(m.material), m.energy.T
    :he, (ef, cell) -> temperature(e, gas, ef, T[cell])
end

# NEW SECTION: a gas along an isentrope; `nothing`, a fluid of constant density with its pressure over it

@inline enthalpy(gas::EnergyOf, T) = energy(_enthalpy_of(gas), gas.material, T)
@inline _enthalpy_of(gas) = SensibleEnthalpy(; Tref=_zero_enthalpy(gas.energy))
@inline _zero_enthalpy(e) = e.Tref
@inline _zero_enthalpy(::TotalEnergy) = 0.0
@inline specific_heat(gas::EnergyOf, T) = oftype(T, value_at(gas.material.cp, (T,), 1))

# pressure and temperature after the enthalpy changes by dh at constant entropy: to the total state with dh = U²/2, from it
# with dh = -U²/2; the heat capacity at the mean temperature
@inline isentropic(::Nothing, p, T, dh) = (p + dh, T)
@inline function isentropic(gas::EnergyOf, p, T, dh)
    T₂ = adiabatic(gas, T, dh)
    p*(T₂/T)^(specific_heat(gas, (T + T₂)/2)/oftype(T, _R(gas.material))), T₂
end
@inline adiabatic(gas::EnergyOf, T, dh) = temperature(_enthalpy_of(gas), gas.material, enthalpy(gas, T) + dh, T)
# the kinetic energy of the flow from T0, at most that of a sonic one
@inline subsonic(::Nothing, T0, K) = K
@inline subsonic(gas, T0, K) = (c = specific_heat(gas, T0); γ = _gamma(c, oftype(c, _R(gas.material))); min(K, c*T0*(γ - 1)/(γ + 1)))

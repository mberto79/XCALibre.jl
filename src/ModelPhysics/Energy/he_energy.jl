export SensibleEnthalpy, InternalEnergy, TotalEnergy
export thermo_Psi!, pressure_compressibility

"""
    SensibleEnthalpy(; Tref, T_limits=nothing)

Energy as the sensible enthalpy `he = ∫cp dT` from `Tref` (`cp (T - Tref)` for a constant `cp`) of a compressible flow, with the pressure work and the
kinetic-energy terms: owns `he` (solved at `AfterMomentum()`) and `T` (derived), and the face values and
work fields its equation reads. `T_limits = (Tmin, Tmax)` clamps the temperature after each energy solve.
"""
struct SensibleEnthalpy{T,L} <: AbstractEnergyModel
    Tref::T
    T_limits::L
end
SensibleEnthalpy(; Tref, T_limits=nothing) = SensibleEnthalpy(Tref, T_limits)

"""
    InternalEnergy(; Tref, T_limits=nothing)

Energy as the internal energy `he = ∫cv dT` from `Tref`, `cv = cp - R` (`cv (T - Tref)` for a constant `cp`), with the pressure work `-p ∇·U` and no
kinetic-energy terms: owns `he` (solved at `AfterMomentum()`) and `T` (derived). `T_limits = (Tmin, Tmax)` clamps
the temperature after each energy solve.
"""
struct InternalEnergy{T,L} <: AbstractEnergyModel
    Tref::T
    T_limits::L
end
InternalEnergy(; Tref, T_limits=nothing) = InternalEnergy(Tref, T_limits)

const HeEnergy = Union{SensibleEnthalpy,InternalEnergy}
units(::Type{<:HeEnergy}) = (Tref=SI.temperature, T_limits=SI.temperature)

"""
    TotalEnergy()

Energy as the total energy `rhoE` of a density-based algorithm (`Godunov()`), which advances `rhoE` and
recovers `T` through the equation of state: owns `rhoE` and `T`, both written by the algorithm, and the
face values `Tf`.
"""
struct TotalEnergy <: AbstractEnergyModel end

fields(::TotalEnergy) = (rhoE=work_field(ScalarField; units=SI.pressure),
    T=FieldSpec(ScalarField; units=SI.temperature, solved=false, predicted=false), Tf=work_field(FaceScalarField; units=SI.temperature))
update!(::Bound{<:TotalEnergy}) = nothing

fields(::HeEnergy) = (he=FieldSpec(ScalarField; units=SI.specific_energy, predicted=false), T=FieldSpec(ScalarField; units=SI.temperature, solved=false, predicted=false),
    hef=work_field(FaceScalarField; units=SI.specific_energy),
    K=work_field(ScalarField; units=SI.specific_energy), Kf=work_field(FaceScalarField; units=SI.specific_energy),
    rhoK=FieldSpec(ScalarField; units=SI.pressure, solved=false, output=false),
    S_he=work_field(ScalarField; units=SI.pressure*SI.frequency), keff=work_field(FaceScalarField; units=SI.dynamic_viscosity))
dependencies(::Type{<:HeEnergy}) = (:U, :Uf, :p, :rho, :mdotf, :mueff, :gammaf, :Pr)
slot(::HeEnergy) = AfterMomentum()

function setup(m::HeEnergy, state)
    (; he, T, K, S_he, keff, rho, mdotf, region) = state
    (; schemes, boundaries) = region.numerics
    isnothing(region.numerics.solvers.he.limit) || throw(Removed08("solvers.he = SolverSetup(limit=(Tmin, Tmax))",
        "give the temperature limits to the energy model, `$(nameof(typeof(m)))(T_limits=(Tmin, Tmax))`"))
    msh = mesh(region)
    divK = ScalarField(msh)
    dKdt = ScalarField(msh)
    Phi = ScalarField(msh) # viscous heating: ∇·(τeff·U) for h, τeff:∇U for e
    g = _total_gradient(m, schemes.he, he, K, msh, region, boundaries.he)
    energy_eqn = Equation(
        Time(rho, he) + _he_convection(schemes.he.divergence, mdotf, he, g) - Laplacian(keff, he)
        == Source(S_he) - Source(divK) - Source(dKdt) + Source(Phi); region)
    rates = _energy_rates(m, energy_eqn.time_term, state, S_he, dKdt, region)
    gradU = bind!(region, grad(state.U; buffer=state.Uf)) # the viscous work reads its face values
    stress = bind_term(ViscousStress(state.mueff, state.U), schemes.U, region, gradU)
    (; energy_eqn, divK, dKdt, Phi, total_gradient=g, rates, gradU, stress, gas=ModelFramework.params(region.models.material))
end

# the internal-energy equation has no kinetic-energy flux
_total_gradient(::SensibleEnthalpy, args...) = total_enthalpy_grad(args...)
_total_gradient(::InternalEnergy, args...) = nothing

# dp/dt and d(ρK)/dt, ρK with its old levels: a midpoint step advances it with ρh and p (see advanced!)
_energy_rates(::InternalEnergy, args...) = nothing
_energy_rates(::SensibleEnthalpy, term, state, S_he, dKdt, region) =
    (p=rate(state.p; region, result=S_he), K=rate(state.rhoK; region, result=dKdt))

# the he equation with the coefficients and sources of the current flow, then T from he
function update!(m::Bound{<:HeEnergy})
    (; he, params, gas) = m
    diffusivity!(m)
    _sources!(params, m)
    solve!(m.energy_eqn)
    isnothing(params.T_limits) || clamp!(he.values, (energy(params, gas, eltype(he.values)(Tl)) for Tl ∈ params.T_limits)...)
    temperature!(m)
end
# T from he, Newton from the current T where cₚ is a law
temperature!(m) = (m.T.values .= temperature.(Ref(m.params), Ref(m.gas), m.he.values, m.T.values); nothing)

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
function kinetic_energy!(::SensibleEnthalpy, m)
    (; rhoK, rho, U) = m
    foreach_cell(i -> rhoK[i] = _rhoK(rho, U, i), rhoK)
end
@inline _rhoK(rho, U, i) = rho[i]*_kinetic(U[i])
# ρh, ρK and p advanced: K follows the advanced U and h keeps ρ(h + K) - p, so h - RT = s
total_energy!(::InternalEnergy, m) = nothing
function total_energy!(e::SensibleEnthalpy, m)
    (; he, rhoK, rho, U, p, T, gas) = m
    foreach_cell(he) do i
        he[i] = advanced_enthalpy(e, gas, he[i] + (rhoK[i] - _rhoK(rho, U, i) - p[i])/rho[i], T[i])
    end
    kinetic_energy!(e, m)
end
# with a constant cₚ, h - RT = s is h = γ(s + R·Tref); else T solves e(T) = s + R·Tref, e the internal energy
@inline advanced_enthalpy(e, gas::IdealGas{<:Real}, s, guess) =
    (γ = _gamma(gas); γ*(s + _R(gas)*oftype(γ, e.Tref)))
@inline advanced_enthalpy(e, gas, s, guess) =
    energy(e, gas, temperature(InternalEnergy(e.Tref, nothing), gas, s + _R(gas)*oftype(s, e.Tref), guess))

# the diffusivity of he at the faces, keff/c
diffusivity!(m) = nothing
diffusivity!(m::Bound{<:HeEnergy}) = _conductivity!(m.params, m)
_conductivity!(::SensibleEnthalpy, m) = @. m.keff.values = m.mueff.values / m.Pr.values
_conductivity!(::InternalEnergy, m) = @. m.keff.values = m.mueff.values * m.gammaf.values / m.Pr.values # keff/cv = mueff γ/Pr

# h + K: kinetic-energy transport, dp/dt and the viscous work ∇·(τ·U)
function _sources!(::SensibleEnthalpy, m)
    (; U, rho, mdotf, he, K, Kf, rhoK, region, energy_eqn, divK, Phi, total_gradient, rates, gradU, stress) = m
    # the solver refreshed ∇U from the predicted U; the viscous work reads its face values
    Uf = gradU.buffer
    foreach_cell(K) do i
        K[i] = _kinetic(U[i])
    end
    # K takes the face interpolation of the he convection term, so h + K is convected
    # by one discrete operator; boundary faces keep K of the boundary velocity
    foreach_face(Kf) do i
        Kf[i] = _kinetic(Uf[i])
    end
    kinetic_face!(mesh(region), Kf, K, he, total_gradient, mdotf, find_term(Divergence, energy_eqn).type.scheme)
    @. Kf.values *= mdotf.values
    div!(Div(Kf; mesh=mesh(region), result=divK))
    @. rhoK.values = rho.values*K.values
    ddt!(rates.K)
    ddt!(rates.p)
    viscous_work!(mesh(region), Phi, stress, gradU, Uf, mdotf, region.numerics.boundaries.U, region.clock.time)
end

# e: pressure work -p ∇·U and the dissipation τ:∇U, no kinetic terms
function _sources!(::InternalEnergy, m)
    (; p, S_he, mueff, divK, dKdt, Phi, gradU, region) = m
    @. divK.values = 0
    @. dKdt.values = 0
    G = gradU.result
    foreach_cell(S_he) do i
        S_he[i] = -p[i]*tr(G[i])
    end
    viscous_dissipation!(Phi, declared_view(region, mueff), gradU, region.numerics.boundaries.U, mesh(region)) # the momentum's cell μ_eff
end

# NEW SECTION: thermodynamics of he = ∫c dT from Tref: c = cₚ for the enthalpy, cᵥ for the internal energy

capacity(::SensibleEnthalpy, gas) = gas.cp
capacity(::InternalEnergy, gas) = cv(gas)
@inline energy(e::HeEnergy, gas, T) = integral(capacity(e, gas), oftype(T, e.Tref), T) # Tref in the field precision
@inline temperature(e::HeEnergy, gas, he, guess) = inverse_integral(capacity(e, gas), oftype(he, e.Tref), he, oftype(he, guess))
energy_variable(::HeEnergy) = :he
# ψ = ρ/p of the ideal gas; Newton from `guess` where cₚ is a law
@inline compressibility(e::HeEnergy, gas, he, guess) = _compressibility(capacity(e, gas), e, gas, he, guess)
@inline _compressibility(c::Real, e, gas, he, guess) = c/(_R(gas)*(he + c*oftype(he, e.Tref)))
@inline _compressibility(c, e, gas, he, guess) = 1/(_R(gas)*temperature(e, gas, he, guess))

"""
    EnergyOf(energy, material)

The energy-model variable of a temperature, `EnergyOf(e, gas)(T)`: what a `FixedTemperature` on `he` gives its face.
"""
struct EnergyOf{E,M}
    energy::E
    material::M
end
@inline (c::EnergyOf)(T) = energy(c.energy, c.material, T)

"""
    pressure_compressibility(energy, ψ, γ)

∂ρ/∂p of an ideal gas at what the energy equation, solved after the pressure, holds fixed: the entropy for the
enthalpy, whose dp/dt follows the pressure (ψ/γ); the internal energy for `e`, which follows the density (ψ). The
`CPISO` pressure equation takes it implicitly, so a pass leaves no first-order energy–pressure coupling error. An
energy model for `CPISO` defines it.
"""
pressure_compressibility(::SensibleEnthalpy, ψ, γ) = ψ/γ
pressure_compressibility(::InternalEnergy, ψ, γ) = ψ

# ψ at the cells and at the faces (he with its boundary values)
function thermo_Psi!(model::Physics, Psi::ScalarField)
    (; he, T) = model.energy
    Psi.values .= compressibility.(Ref(model.energy.params), Ref(ModelFramework.params(model.material)), he.values, T.values)
end
function thermo_Psi!(model::Physics, Psif::FaceScalarField, time, boundaries)
    (; hef, he) = model.energy
    e = model.energy.params
    interpolate!(model.domain, hef, he)
    correct_boundaries!(model.domain, hef, he, boundaries.he, time)
    Psif.values .= compressibility.(Ref(e), Ref(ModelFramework.params(model.material)), hef.values, max(300, e.Tref))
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
    isnothing(g.K.raw) || grad!(g.K.raw)
    grad!(g.K)
    _limit_total!(g.K.limiter, g)
end

_limit_total!(::NoLimiter, g) = nothing
function _limit_total!(limiter, g)
    ∇h, ∇K, rawK = g.h.result, g.K.result, g.K.raw.result
    @. g.H.values = g.h.field.values + g.K.field.values
    _add!(∇h, rawK, 1)
    limit!(limiter, g.h, g.H, g.K.work)
    _add!(∇h, ∇K, -1)
end
_add!(a, b, σ) = foreach(c -> (x = getfield(a, c).values; x .+= σ .* getfield(b, c).values), (:x, :y, :z))

# without the kinetic flux the equation binds and refreshes the gradient of he
_he_convection(scheme, mdotf, he, ::Nothing) = Divergence(mdotf, he)
_he_convection(scheme, mdotf, he, g) = Divergence(scheme, mdotf, he, g.h)

# K between two cells with the face weights of the he matrix; its correction is that of h + K less that of h, so
# h ≫ K cancels no digits of K
kinetic_face!(mesh, Kf, K, he, ::Nothing, mdotf, s) = interior_face_values!(mesh, Kf) do face, f, P, N
    sf = matrix_scheme(s, face)
    _kinetic_value(sf, face, mdotf[f], K, P, N, () -> face_correction(sf, face, mdotf[f], CellPair(K, nothing, P, N)))
end
function kinetic_face!(mesh, Kf, K, he, g, mdotf, s)
    grad!(g)
    H, ∇H, ∇h = Pointwise(+, he, K), Pointwise(+, g.h.result, g.K.result), g.h.result
    interior_face_values!(mesh, Kf) do face, f, P, N
        F, sf = mdotf[f], matrix_scheme(s, face)
        _kinetic_value(sf, face, F, K, P, N,
            () -> face_correction(sf, face, F, CellPair(H, ∇H, P, N)) - face_correction(sf, face, F, CellPair(he, ∇h, P, N)))
    end
end
@inline function _kinetic_value(s, face, F, K, P, N, correction)
    wP, wN = face_weights(s, face, F)
    v = wP*K[P] + wN*K[N]
    has_correction(s) ? v + correction() : v
end

function viscous_dissipation!(Phi::ScalarField, mu, gradU, U_BCs, mesh)
    G = gradU.result
    foreach_cell(Phi) do i
        Phi[i] = mu[i]*_devS2(G[i]) # τ:∇U = μ 2 dev(S):dev(S)
    end
    zero_patch_cells!(BC -> BC isa Union{Slip,Symmetry}, Phi, mesh, U_BCs) # no shear stress at the patch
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
@inline _enthalpy_of(gas) = SensibleEnthalpy(gas.energy.Tref, nothing)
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

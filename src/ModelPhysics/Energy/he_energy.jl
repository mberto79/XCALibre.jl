export SensibleEnthalpy, InternalEnergy, TotalEnergy
export pressure_compressibility, viscous_dissipation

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
    T=FieldSpec(ScalarField; units=SI.temperature, solved=false, predicted=false), Tf=face_values(FaceScalarField, :T; units=SI.temperature),
    kappaf=work_field(FaceScalarField; units=SI.conductivity))
update!(::Bound{<:TotalEnergy}) = nothing

fields(::SensibleEnthalpy) = (; _he_fields()..., rhoK=FieldSpec(ScalarField; units=SI.pressure, solved=false, output=false))
fields(::InternalEnergy) = _he_fields()
_he_fields() = (he=FieldSpec(ScalarField; units=SI.specific_energy, predicted=false), T=FieldSpec(ScalarField; units=SI.temperature, solved=false, predicted=false),
    hef=face_values(FaceScalarField, :he; units=SI.specific_energy), keff=work_field(FaceScalarField; units=SI.dynamic_viscosity))
slot(::HeEnergy) = AfterCorrection()

# ∂(ρh)/∂t + ∇⋅(ṁh) - ∇⋅(κ∇h) = ∂p/∂t - ∂(ρK)/∂t - ∇⋅(ṁK) + ∇⋅(τ⋅U) + ρU⋅g, h and K convected as one total enthalpy
@maths function energy_equation((; he, U, p, rho, rhoK, mdotf, nu, nut, keff, gravity, area)::SensibleEnthalpy)
    τ = ViscousStress(rho*(nu + nut), U)
    work = div(upwind(U, mdotf) ⋅ traction(τ)*area)
    weight = isnothing(gravity) ? false : rho*(U ⋅ gravity)
    Time(rho, he) + Divergence(mdotf, he; with=magsqr(U)/2) - Laplacian(keff, he) == ddt(p) - ddt(rhoK) + work + weight
end
# ∂(ρe)/∂t + ∇⋅(ṁe) - ∇⋅(κ∇e) = τ:∇U - p∇⋅U
@maths energy_equation((; he, U, p, rho, mdotf, nu, nut, keff)::InternalEnergy) =
    Time(rho, he) + Divergence(mdotf, he) - Laplacian(keff, he) == viscous_dissipation(rho*(nu + nut), U) - p*tr(grad(U))

@maths function update!((; he, T_limits, material, self)::HeEnergy)
    linearise!(self)
    kinetic!(self) # of the corrected velocity
    solve!(energy_equation(self); bounds=isnothing(T_limits) ? () : energy.(self.params, material, T_limits))
end
# the diffusivity of he at the faces, ρ(ν/Pr + α_t)cₚ/c
@maths linearise!((; keff, rho, nu, nut, Pr, Pr_t, gamma, self)::HeEnergy) =
    keff .= rho*(nu/Pr + eddy_diffusivity(nut, Pr; Pr_t))*heat_ratio(self.params, gamma)
heat_ratio(::SensibleEnthalpy, γ) = 1
heat_ratio(::InternalEnergy, γ) = γ

# he where it does not yield T: T is what the case gives (initial value, initialise!, a restart holding T only)
@maths start!((; he, T, material, self)::HeEnergy) = he .= energy_giving.(self.params, material, he, T)
@inline energy_giving(e, gas, he, T) = ifelse(temperature(e, gas, he, T) == T, he, energy(e, gas, T))

# T from he, Newton from the current T where cₚ is a law, and ρK, whose old levels a time scheme keeps
@maths function derived!((; he, T, material, self)::HeEnergy)
    T .= temperature.(self.params, material, he, T)
    kinetic!(self)
end
kinetic!(::Bound{<:InternalEnergy}) = nothing
@maths kinetic!((; rhoK, rho, U)::SensibleEnthalpy) = rhoK .= rho*magsqr(U)/2

# after a midpoint advance of ρh, ρK and p: K follows the advanced U and h keeps ρ(h + K) - p, so h - RT = s
advanced!(m::Bound{<:HeEnergy}) = (total_enthalpy!(m); derived!(m))
total_enthalpy!(::Bound{<:InternalEnergy}) = nothing
@maths total_enthalpy!((; he, rhoK, rho, U, p, T, material, self)::SensibleEnthalpy) =
    he .= advanced_enthalpy.(self.params, material, he + (rhoK - rho*magsqr(U)/2 - p)/rho, T)
# with a constant cₚ, h - RT = s is h = γ(s + R·Tref); else T solves e(T) = s + R·Tref, e the internal energy
@inline advanced_enthalpy(e, gas::IdealGas{<:Real}, s, guess) =
    (γ = _gamma(gas); γ*(s + _R(gas)*oftype(γ, e.Tref)))
@inline advanced_enthalpy(e, gas, s, guess) =
    energy(e, gas, temperature(InternalEnergy(; e.Tref), gas, s + _R(gas)*oftype(s, e.Tref), guess))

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
    viscous_dissipation(μ, U)

The heat that friction gives per unit volume, `τ:∇U = 2μ dev(S):dev(S)`, zero beside a patch that carries no shear.
"""
function viscous_dissipation end
function Maths.apply(self, ::typeof(viscous_dissipation), μ, U)
    region = self.region
    ∇U = Maths.gradient(region, U; limited=false)
    formula = @field $(Maths._done(μ))*2*magsqr(dev(symm(∇U.result)))
    ε = get!(() -> ScalarField(region), region.cache, (viscous_dissipation, formula))
    made_by!(region, ε, formula) do
        ε .= formula
        zero_patch_cells!(bc -> bc isa Union{Slip,Symmetry}, ε, mesh(region), ∇U.bcs)
    end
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
@inline specific_heat(gas::EnergyOf, T) = value_at(gas.material.cp, T)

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

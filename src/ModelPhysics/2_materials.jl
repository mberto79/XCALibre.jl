export AbstractMaterial, Newtonian, IdealGas, ConductingSolid, TwoPhaseMixture, Sutherland, PrandtlNumber

"""
    AbstractMaterial <: AbstractModel

Supertype of materials: what the substance is. A material owns every property (`rho`, `nu`, `cp`, ... and their
face values) and updates the ones that vary (`update!`); flow, energy and turbulence models read them by name.
Pointwise it answers `density(m, p, T)`, `psi(m, T)`, `enthalpy(m, T)`, `temperature(m, h)`,
`specific_heat(m, T)` and `sound_speed(m, p, T)` where they apply; `XCALibre.Testing.test_material` checks them.
"""
abstract type AbstractMaterial <: AbstractModel end

# NEW SECTION: laws

"""
    Sutherland(; mu_ref, T_ref, S)

Sutherland's law of the dynamic viscosity, μ = μ_ref (T/T_ref)^(3/2) (T_ref + S)/(T + S). Reads `T`.
"""
struct Sutherland{M,T,S}
    mu_ref::M
    T_ref::T
    S::S
end
Sutherland(; mu_ref, T_ref, S) = Sutherland(_float(mu_ref), _float(T_ref), _float(S))
Adapt.@adapt_structure Sutherland
(law::Sutherland)(T) = law.mu_ref*(T/law.T_ref)^oftype(T, 3/2)*(law.T_ref + law.S)/(T + law.S)

# NEW SECTION: materials

"""
    Newtonian(; nu, rho=1.0)
    Newtonian(; mu, rho=1.0)

A Newtonian fluid of constant kinematic viscosity `nu`, or dynamic viscosity `mu`, and density `rho`.
"""
struct Newtonian{N,M,R} <: AbstractMaterial
    nu::N
    mu::M
    rho::R
end
function Newtonian(; nu=nothing, mu=nothing, rho=InSI(1.0))
    (nu === nothing) == (mu === nothing) && throw(ArgumentError("Newtonian takes one of `nu` and `mu`"))
    Newtonian(_float(nu), _float(mu), _float(rho))
end
_float(x::Real) = float(x) # a quantity converts exactly at bind
_float(x) = x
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
    IdealGas(; cp, gamma, nu or mu, kappa=PrandtlNumber(0.7))

A calorically perfect ideal gas, `R = cp(1 - 1/γ)`: a constant kinematic viscosity `nu`, or a law of the
dynamic viscosity `mu = Sutherland(...)`, which the material updates from `T`.
"""
struct IdealGas{C,G,V,K} <: AbstractMaterial
    cp::C
    gamma::G
    viscosity::V
    kappa::K
end
function IdealGas(; cp, gamma, nu=nothing, mu=nothing, kappa=PrandtlNumber(0.7))
    (nu === nothing) == (mu === nothing) && throw(ArgumentError("IdealGas takes one of `nu` and `mu`"))
    nu === nothing && !(mu isa Sutherland) && throw(ArgumentError(
        "IdealGas(mu=...) takes a law of the dynamic viscosity (Sutherland(...)); give a constant as nu"))
    IdealGas(cp, gamma, something(nu, mu), kappa)
end

"""
    ConductingSolid(; rho, cp, kappa)

A solid of density `rho`; heat capacity `cp` and conductivity `kappa` constant or laws of the temperature
(`MaterialCoefficients`, e.g. from `material_coefficients(Aluminium())`).
"""
struct ConductingSolid{T,C,K} <: AbstractMaterial
    rho::T
    cp::C
    kappa::K
end
ConductingSolid(; rho, cp, kappa) = ConductingSolid(rho, cp, kappa)

"""
    TwoPhaseMixture(; sigma=0.0, phases...)

Two phases, each a material by name (`water = Newtonian(...), air = Newtonian(...)`), the first one
tracked by the volume fraction `alpha` of a `VOF` or `DriftFlux` flow; `sigma` the surface tension of the pair.
"""
struct TwoPhaseMixture{P<:NamedTuple,T} <: AbstractMaterial
    phases::P
    sigma::T
end
function TwoPhaseMixture(; sigma=0.0, phases...)
    length(phases) == 2 || throw(ArgumentError("TwoPhaseMixture takes two phases by name, got $(keys(phases))"))
    TwoPhaseMixture(NamedTuple(phases), sigma)
end

# a density that varies is written with the results
_variable_density() = FieldSpec(ScalarField; units=SI.density, solved=false, predicted=false)
# a property given as a constant is a ConstantScalar; a law of the temperature, a field
_law_type(::Real, F) = ConstantScalar
_law_type(law, F) = F
fields(::Newtonian) = (nu=work_field(ConstantScalar; units=SI.kinematic_viscosity),
    nuf=work_field(ConstantScalar; units=SI.kinematic_viscosity),
    rho=work_field(ConstantScalar; units=SI.density), rhof=work_field(ConstantScalar; units=SI.density))
constants(m::Newtonian) = (nu=kinematic_viscosity(m), nuf=kinematic_viscosity(m), rho=m.rho, rhof=m.rho)
fields(m::IdealGas) = (nu=work_field(_law_type(m.viscosity, ScalarField); units=SI.kinematic_viscosity),
    nuf=work_field(_law_type(m.viscosity, FaceScalarField); units=SI.kinematic_viscosity),
    rho=_variable_density(), rhof=work_field(FaceScalarField; units=SI.density),
    cp=work_field(ConstantScalar; units=SI.specific_heat), gamma=work_field(ConstantScalar),
    Pr=work_field(ConstantScalar), R=work_field(ConstantScalar; units=SI.specific_heat))
constants(m::IdealGas) = (_constant_viscosity(m.viscosity)..., cp=m.cp, gamma=m.gamma, Pr=m.kappa.Pr, R=_R(m))
_constant_viscosity(nu::Real) = (nu=nu, nuf=nu)
_constant_viscosity(law) = (;)
fields(m::ConductingSolid) = (k=work_field(_law_type(m.kappa, ScalarField); units=SI.conductivity),
    kf=work_field(_law_type(m.kappa, FaceScalarField); units=SI.conductivity),
    cp=work_field(_law_type(m.cp, ScalarField); units=SI.specific_heat), rho=work_field(ConstantScalar; units=SI.density),
    rhocp=work_field(_law_type(m.cp, ScalarField)), rDf=work_field(_law_type(m.kappa, FaceScalarField)))
constants(m::ConductingSolid) = (rho=m.rho, _conduction_constants(m.kappa)..., _capacity_constants(m.rho, m.cp)...)
_conduction_constants(kappa::Real) = (k=kappa, kf=kappa, rDf=1/kappa)
_conduction_constants(law) = (;)
_capacity_constants(rho, cp::Real) = (cp=cp, rhocp=rho*cp)
_capacity_constants(rho, law) = (;)
fields(::TwoPhaseMixture) = (rho=_variable_density(), rhof=work_field(FaceScalarField; units=SI.density),
    nu=work_field(ScalarField; units=SI.kinematic_viscosity), nuf=work_field(FaceScalarField; units=SI.kinematic_viscosity))
units(::Type{<:Newtonian}) = (nu=SI.kinematic_viscosity, mu=SI.dynamic_viscosity, rho=SI.density)
units(::Type{<:IdealGas}) = (cp=SI.specific_heat, viscosity=SI.kinematic_viscosity, gamma=SI.dimensionless, kappa=SI.conductivity)
units(::Type{<:ConductingSolid}) = (rho=SI.density, cp=SI.specific_heat, kappa=SI.conductivity)
units(::Type{<:Sutherland}) = (mu_ref=SI.dynamic_viscosity, T_ref=SI.temperature, S=SI.temperature_difference)
units(::Type{<:TwoPhaseMixture}) = (sigma=SI.surface_tension,)

dependencies(::Type{<:IdealGas{<:Any,<:Any,<:Sutherland}}) = (:T,)
dependencies(::Type{<:ConductingSolid}) = (:T,)
dependencies(::Type{<:ConductingSolid{<:Any,<:Real,<:Real}}) = ()

update!(m::Bound{<:AbstractMaterial}) = derived!(m)

function derived!(m::Bound{<:IdealGas{<:Any,<:Any,<:Sutherland}})
    (; nu, nuf, rho, T) = m
    law = m.params.viscosity
    foreach_cell(nu) do i
        @inbounds nu[i] = law(T[i])/rho[i]
    end
    interpolate!(mesh(m.region), nuf, nu)
end

# the properties of the solid given as laws of T, with the face conductance and ρcₚ the conduction equation reads
derived!(m::Bound{<:ConductingSolid}) = (_conduction!(m.params.kappa, m); _capacity!(m.params.cp, m); nothing)
_conduction!(::Real, m) = nothing
function _conduction!(kappa, m)
    (; k, kf, rDf, T) = m
    @. k.values = kappa(T.values)
    interpolate_harmonic!(mesh(m.region), kf, k)
    @. rDf.values = inv(kf.values)
end
_capacity!(::Real, m) = nothing
function _capacity!(law, m)
    (; cp, rho, rhocp, T) = m
    @. cp.values = law(T.values)
    @. rhocp.values = rho.values * cp.values
end

# NEW SECTION: pointwise answers

_R(m::IdealGas) = m.cp*(1 - 1/m.gamma)
density(m::IdealGas, p, T) = p/(_R(m)*T)
psi(m::IdealGas, T) = 1/(_R(m)*T)
enthalpy(m::IdealGas, T) = m.cp*T
temperature(m::IdealGas, h) = h/m.cp
specific_heat(m::IdealGas, T) = m.cp
sound_speed(m::IdealGas, p, T) = sqrt(m.gamma*_R(m)*T)
enthalpy(m::ConductingSolid, T) = m.cp*T
temperature(m::ConductingSolid, h) = h/m.cp
specific_heat(m::ConductingSolid, T) = _at(m.cp, T)
_at(c::Real, T) = c
_at(law, T) = law(T)

# the bound material of an algorithm, whose properties its start reads
material(solver::Bound) = _material(solver.models...)
_material(m::Bound{<:AbstractMaterial}, ms...) = m
_material(m, ms...) = _material(ms...)
_material() = nothing

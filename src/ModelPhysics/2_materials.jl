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
@kwdef struct Sutherland{T}
    mu_ref::T
    T_ref::T
    S::T
end
Sutherland(x::Real...) = Sutherland{promote_type(map(typeof, x)...)}(x...)
Adapt.@adapt_structure Sutherland
(law::Sutherland)(T) = law.mu_ref*(T/law.T_ref)^oftype(T, 3/2)*(law.T_ref + law.S)/(T + law.S)

# NEW SECTION: materials

"""
    Newtonian(; nu, rho=1.0)
    Newtonian(; mu, rho=1.0)

A Newtonian fluid of constant kinematic viscosity `nu`, or dynamic viscosity `mu`, and density `rho`.
"""
struct Newtonian{T} <: AbstractMaterial
    nu::T
    mu::T
    rho::T
end
function Newtonian(; nu=nothing, mu=nothing, rho=1.0)
    (nu === nothing) == (mu === nothing) && throw(ArgumentError("Newtonian takes one of `nu` and `mu`"))
    nu, mu, rho = mu === nothing ? promote(nu, nu*rho, rho) : promote(mu/rho, mu, rho)
    Newtonian(nu, mu, rho)
end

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
struct IdealGas{T,V,K} <: AbstractMaterial
    cp::T
    gamma::T
    viscosity::V
    kappa::K
end
function IdealGas(; cp, gamma, nu=nothing, mu=nothing, kappa=PrandtlNumber(0.7))
    (nu === nothing) == (mu === nothing) && throw(ArgumentError("IdealGas takes one of `nu` and `mu`"))
    nu === nothing && !(mu isa Sutherland) && throw(ArgumentError(
        "IdealGas(mu=...) takes a law of the dynamic viscosity (Sutherland(...)); give a constant as nu"))
    cp, gamma = promote(cp, gamma)
    IdealGas(cp, gamma, something(nu, mu), kappa)
end

"""
    ConductingSolid(; rho, cp, kappa)

A solid of density `rho`; heat capacity `cp` and conductivity `kappa` constant or laws of the temperature
(`MaterialCoefficients`, e.g. from `material_coefficients(Aluminium())`).
"""
@kwdef struct ConductingSolid{T,C,K} <: AbstractMaterial
    rho::T
    cp::C
    kappa::K
end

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
    TwoPhaseMixture(NamedTuple(phases), float(sigma))
end

const _PROPERTY = (solved=false, output=false, predicted=false)
_property(F, u) = FieldSpec(F; units=u, _PROPERTY...)
fields(::Newtonian) = (nu=_property(ConstantScalar, SI.kinematic_viscosity), nuf=_property(ConstantScalar, SI.kinematic_viscosity),
    rho=_property(ConstantScalar, SI.density), rhof=_property(ConstantScalar, SI.density))
constants(m::Newtonian) = (nu=m.nu, nuf=m.nu, rho=m.rho, rhof=m.rho)
fields(m::IdealGas) = (nu=_property(_viscosity_type(m.viscosity, ScalarField), SI.kinematic_viscosity),
    nuf=_property(_viscosity_type(m.viscosity, FaceScalarField), SI.kinematic_viscosity),
    rho=_property(ScalarField, SI.density), rhof=_property(FaceScalarField, SI.density),
    cp=_property(ConstantScalar, SI.specific_heat), gamma=_property(ConstantScalar, nothing),
    Pr=_property(ConstantScalar, nothing), R=_property(ConstantScalar, SI.specific_heat))
constants(m::IdealGas) = (_constant_viscosity(m.viscosity)..., cp=m.cp, gamma=m.gamma, Pr=m.kappa.Pr, R=_R(m))
_constant_viscosity(nu::Real) = (nu=nu, nuf=nu)
_constant_viscosity(law) = (;)
_viscosity_type(::Sutherland, F) = F
_viscosity_type(nu, F) = ConstantScalar
_law_type(::Real, F) = ConstantScalar
_law_type(law, F) = F
fields(m::ConductingSolid) = (k=_property(_law_type(m.kappa, ScalarField), SI.conductivity),
    kf=_property(_law_type(m.kappa, FaceScalarField), SI.conductivity), cp=_property(_law_type(m.cp, ScalarField), SI.specific_heat),
    rho=_property(ConstantScalar, SI.density), rhocp=_property(_law_type(m.cp, ScalarField), nothing),
    rDf=_property(_law_type(m.kappa, FaceScalarField), nothing))
constants(m::ConductingSolid{<:Any,<:Real,<:Real}) = (k=m.kappa, kf=m.kappa, cp=m.cp, rho=m.rho, rhocp=m.rho*m.cp, rDf=1/m.kappa)
constants(m::ConductingSolid) = (rho=m.rho,)
fields(::TwoPhaseMixture) = (rho=_property(ScalarField, SI.density), rhof=_property(FaceScalarField, SI.density),
    nu=_property(ScalarField, SI.kinematic_viscosity), nuf=_property(FaceScalarField, SI.kinematic_viscosity))
units(::Type{<:Newtonian}) = (nu=SI.kinematic_viscosity, mu=SI.dynamic_viscosity, rho=SI.density)
units(::Type{<:IdealGas}) = (cp=SI.specific_heat, viscosity=SI.kinematic_viscosity)
units(::Type{<:IdealGas{<:Any,<:Sutherland}}) = (cp=SI.specific_heat,)
units(::Type{<:ConductingSolid}) = (rho=SI.density, cp=SI.specific_heat, kappa=SI.conductivity)
units(::Type{<:Sutherland}) = (mu_ref=SI.dynamic_viscosity, T_ref=SI.temperature, S=SI.temperature)
units(::Type{<:TwoPhaseMixture}) = (sigma=SI.surface_tension,)

dependencies(::Type{<:IdealGas{<:Any,<:Sutherland}}) = (:T,)
dependencies(::Type{<:ConductingSolid}) = (:T,)
dependencies(::Type{<:ConductingSolid{<:Any,<:Real,<:Real}}) = ()

update!(m::Bound{<:AbstractMaterial}) = derived!(m)

function derived!(m::Bound{<:IdealGas{<:Any,<:Sutherland}})
    (; nu, nuf, rho, T) = m
    law = m.params.viscosity
    foreach_cell(nu) do i
        @inbounds nu[i] = law(T[i])/rho[i]
    end
    interpolate!(mesh(m.region), nuf, nu)
end

# k and cₚ of the solid at T, with the face conductance and ρcₚ the conduction equation reads
function derived!(m::Bound{<:ConductingSolid})
    (; k, kf, cp, rho, rhocp, rDf, T) = m
    (; kappa) = m.params
    law = m.params.cp
    @. k.values = kappa(T.values)
    @. cp.values = law(T.values)
    interpolate_harmonic!(mesh(m.region), kf, k)
    @. rDf.values = inv(kf.values)
    @. rhocp.values = rho.values
    @. rhocp.values *= cp.values
    nothing
end
derived!(::Bound{<:ConductingSolid{<:Any,<:Real,<:Real}}) = nothing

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
specific_heat(m::ConductingSolid, T) = m.cp

# the bound material of an algorithm, whose properties its start reads
material(solver::Bound) = _material(solver.models...)
_material(m::Bound{<:AbstractMaterial}, ms...) = m
_material(m, ms...) = _material(ms...)
_material() = nothing

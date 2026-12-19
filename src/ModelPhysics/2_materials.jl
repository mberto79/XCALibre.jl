export AbstractMaterial, Newtonian, IdealGas, ConductingSolid, Sutherland

"""
    AbstractMaterial <: AbstractModel

Supertype of materials: what the substance is. A material owns every property (`rho`, `nu`, `cp`, ... and their
face values) and updates the ones that vary (`update!`); flow, energy and turbulence models read them by name.
Pointwise it answers `density(m, p, T)`, `psi(m, T)`, `enthalpy(m, T)`, `temperature(m, h)`,
`specific_heat(m, T)` and `sound_speed(m, p, T)` where they apply; `XCALibre.Testing.test_material` checks them.
Until 0.8.0 a case gives it through `Fluid{...}(...)`.
"""
abstract type AbstractMaterial <: AbstractModel end

"""
    compressible(flow)

Whether the flow model has a density from an equation of state, which sets the form of the energy equation.
"""
compressible(flow) = false
compressible(::AbstractCompressible) = true

# the dimensions of the flow's fields, declared by the legacy flow until flow is a component (7b): a
# density-based flow solves the pressure and the mass flux, a constant-density one their kinematic forms
flow_units(::Nothing) = (;)
flow_units(flow) = (U=SI.velocity, Uf=SI.velocity, p=_pressure(flow), pf=_pressure(flow), mdotf=_flux(flow))
flow_units(flow::AbstractMultiphase) = (U=SI.velocity, Uf=SI.velocity, p=SI.pressure, pf=SI.pressure,
    mdotf=SI.mass_flux, p_rgh=SI.pressure, rho=SI.density, alpha=SI.dimensionless)
_pressure(::AbstractIncompressible) = SI.kinematic_pressure
_pressure(flow) = SI.pressure
_flux(::AbstractIncompressible) = SI.volume_flux
_flux(flow) = SI.mass_flux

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

A Newtonian fluid of constant kinematic viscosity `nu` and density `rho`.
"""
@kwdef struct Newtonian{T} <: AbstractMaterial
    nu::T
    rho::T = 1.0
end
Newtonian(nu::Real, rho::Real) = Newtonian{promote_type(typeof(nu), typeof(rho))}(nu, rho)

"""
    IdealGas(; cp, gamma, Pr, nu)

A calorically perfect ideal gas, `R = cp(1 - 1/γ)`; `nu` is a constant kinematic viscosity or a law of the
dynamic viscosity (`Sutherland(...)`), which the material updates from `T`.
"""
@kwdef struct IdealGas{T,V} <: AbstractMaterial
    cp::T
    gamma::T
    Pr::T
    nu::V
end
IdealGas(cp::Real, gamma::Real, Pr::Real, nu) = IdealGas{promote_type(map(typeof, (cp, gamma, Pr))...),typeof(nu)}(cp, gamma, Pr, nu)

"""
    ConductingSolid(; rho, cp, kappa)

A solid of constant density, heat capacity and conductivity.
"""
@kwdef struct ConductingSolid{T} <: AbstractMaterial
    rho::T
    cp::T
    kappa::T
end
ConductingSolid(x::Real...) = ConductingSolid{promote_type(map(typeof, x)...)}(x...)

const _PROPERTY = (solved=false, output=false, predicted=false)
fields(::Newtonian) = (nu=FieldSpec(ConstantScalar; units=SI.kinematic_viscosity, _PROPERTY...), nuf=FieldSpec(ConstantScalar; units=SI.kinematic_viscosity, _PROPERTY...),
    rho=FieldSpec(ConstantScalar; units=SI.density, _PROPERTY...), rhof=FieldSpec(ConstantScalar; units=SI.density, _PROPERTY...))
fields(m::IdealGas) = (nu=FieldSpec(_viscosity_type(m.nu, ScalarField); units=SI.kinematic_viscosity, _PROPERTY...),
    nuf=FieldSpec(_viscosity_type(m.nu, FaceScalarField); units=SI.kinematic_viscosity, _PROPERTY...),
    rho=FieldSpec(ScalarField; units=SI.density, _PROPERTY...), rhof=FieldSpec(FaceScalarField; units=SI.density, _PROPERTY...),
    cp=FieldSpec(ConstantScalar; units=SI.specific_heat, _PROPERTY...), gamma=FieldSpec(ConstantScalar; _PROPERTY...),
    Pr=FieldSpec(ConstantScalar; _PROPERTY...), R=FieldSpec(ConstantScalar; units=SI.specific_heat, _PROPERTY...))
fields(::ConductingSolid) = (rho=FieldSpec(ConstantScalar; units=SI.density, _PROPERTY...),
    cp=FieldSpec(ConstantScalar; units=SI.specific_heat, _PROPERTY...), k=FieldSpec(ConstantScalar; units=SI.conductivity, _PROPERTY...))
units(::Type{<:Newtonian}) = (nu=SI.kinematic_viscosity, rho=SI.density)
units(::Type{<:IdealGas}) = (cp=SI.specific_heat, nu=SI.kinematic_viscosity)
units(::Type{<:ConductingSolid}) = (rho=SI.density, cp=SI.specific_heat, kappa=SI.conductivity)
units(::Type{<:Sutherland}) = (mu_ref=SI.dynamic_viscosity, T_ref=SI.temperature, S=SI.temperature)
_viscosity_type(::Sutherland, F) = F
_viscosity_type(nu, F) = ConstantScalar

dependencies(::Type{<:IdealGas{<:Any,<:Sutherland}}) = (:T,)

update!(m::Bound{<:AbstractMaterial}) = derived!(m)

function derived!(m::Bound{<:IdealGas{<:Any,<:Sutherland}})
    (; nu, nuf, rho, T) = m
    law = m.params.nu
    foreach_cell(nu) do i
        @inbounds nu[i] = law(T[i])/rho[i]
    end
    interpolate!(nuf, nu)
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
specific_heat(m::ConductingSolid, T) = m.cp

# the material of today's fluids and solids (until 0.8.0)
material(f::Union{Incompressible,Incompressible_MRF}) = Newtonian(f.nu.values, f.rho.values)
material(f::Union{WeaklyCompressible,Compressible}) = IdealGas(f.cp.values, f.gamma.values, f.Pr.values, _law(f))
material(s::Uniform) = ConductingSolid(s.rho.values, s.cp.values, s.k.values)
material(_) = nothing
_law(f) = f.nu.values
_law(f::Union{WeaklyCompressible{<:Any,<:Any,<:Any,<:Any,<:Any,<:SutherlandViscosity},
    Compressible{<:Any,<:Any,<:Any,<:Any,<:Any,<:SutherlandViscosity}}) = Sutherland(f.visc_model.coeffs.mu_ref,
    f.visc_model.coeffs.T_ref, f.visc_model.coeffs.S)

# the bound material of an algorithm, whose properties its start reads
material(solver::Bound) = _material(solver.models...)
_material(m::Bound{<:AbstractMaterial}, ms...) = m
_material(m, ms...) = _material(ms...)
_material() = nothing

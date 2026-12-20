export AbstractMaterial, Newtonian, IdealGas, ConductingSolid, TwoPhaseMixture, PrandtlNumber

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
    any(x -> x isa AbstractLaw, (nu, mu, rho)) && throw(ArgumentError(
        "Newtonian takes constant properties: an incompressible flow has no temperature for a law to read"))
    Newtonian(_float(nu), _float(mu), _float(rho))
end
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

A calorically perfect ideal gas, `R = cp(1 - 1/γ)`, of kinematic viscosity `nu` or dynamic viscosity `mu`
(`ν = μ/ρ` in every cell), each a constant or a law of `T` (`Sutherland(...)`, `Polynomial(:T, ...)`).
"""
struct IdealGas{C,G,N,M,K} <: AbstractMaterial
    cp::C
    gamma::G
    nu::N
    mu::M
    kappa::K
end
function IdealGas(; cp, gamma, nu=nothing, mu=nothing, kappa=PrandtlNumber(0.7))
    (nu === nothing) == (mu === nothing) && throw(ArgumentError("IdealGas takes one of `nu` and `mu`"))
    kappa isa PrandtlNumber || throw(ArgumentError("IdealGas takes the conductivity as `kappa = PrandtlNumber(Pr)`"))
    IdealGas(cp, gamma, _float(nu), _float(mu), kappa)
end

"""
    ConductingSolid(; rho, cp, kappa)

A solid of density `rho`, specific heat `cp` and conductivity `kappa`, each a constant or a law of `T`
(`Polynomial(:T, ...)`, `Tabulated(:T, ...)`, `cryogenic_properties(:aluminium)`).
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
    cp=work_field(ConstantScalar; units=SI.specific_heat), gamma=work_field(ConstantScalar),
    Pr=work_field(ConstantScalar), R=work_field(ConstantScalar; units=SI.specific_heat))
constants(m::IdealGas) = (_constant(m.mu === nothing ? m.nu : nothing, :nu, :nuf)..., cp=m.cp, gamma=m.gamma,
    Pr=m.kappa.Pr, R=_R(m))
fields(m::ConductingSolid) = (k=work_field(_law_type(m.kappa, ScalarField); units=SI.conductivity),
    kf=work_field(_law_type(m.kappa, FaceScalarField); units=SI.conductivity),
    cp=work_field(_law_type(m.cp, ScalarField); units=SI.specific_heat),
    rho=work_field(_law_type(m.rho, ScalarField); units=SI.density),
    rhocp=work_field(_law_type((m.rho, m.cp), ScalarField)))
constants(m::ConductingSolid) = merge(_constant(m.rho, :rho), _constant(m.kappa, :k, :kf), _constant(m.cp, :cp),
    _constant(m.rho isa Real && m.cp isa Real ? m.rho*m.cp : nothing, :rhocp))
# the constants of a property under its names; none for a law
_constant(c::Real, names...) = NamedTuple{names}(map(_ -> c, names))
_constant(law, names...) = (;)
fields(::TwoPhaseMixture) = (rho=_variable_density(), rhof=work_field(FaceScalarField; units=SI.density),
    nu=work_field(ScalarField; units=SI.kinematic_viscosity), nuf=work_field(FaceScalarField; units=SI.kinematic_viscosity))
units(::Type{<:Newtonian}) = (nu=SI.kinematic_viscosity, mu=SI.dynamic_viscosity, rho=SI.density)
units(::Type{<:IdealGas}) = (cp=SI.specific_heat, nu=SI.kinematic_viscosity, mu=SI.dynamic_viscosity, gamma=SI.dimensionless,
    kappa=SI.conductivity)
units(::Type{<:ConductingSolid}) = (rho=SI.density, cp=SI.specific_heat, kappa=SI.conductivity)
units(::Type{<:TwoPhaseMixture}) = (sigma=SI.surface_tension,)

# a material reads the fields its laws read
dependencies(m::AbstractMaterial) = law_dependencies(Tuple(getfield(m, n) for n ∈ fieldnames(typeof(m))))

update!(m::Bound{<:AbstractMaterial}) = derived!(m)

derived!(m::Bound{<:IdealGas}) = _viscosity!(m.params.nu, m.params.mu, m)
_viscosity!(nu, ::Nothing, m) = (evaluate!(m.nu, nu, m); _interpolate_law!(nu, m.nuf, m.nu, m))
function _viscosity!(::Nothing, mu, m)
    (; nu, nuf, rho) = m
    x = law_inputs(mu, m)
    foreach_cell(nu) do i
        @inbounds nu[i] = value_at(mu, x, i)/rho[i]
    end
    interpolate!(mesh(m.region), nuf, nu)
end
_interpolate_law!(::Real, f, φ, m) = nothing
_interpolate_law!(law, f, φ, m) = interpolate!(mesh(m.region), f, φ)

# the properties of the solid given as laws of T, with the face conductivity and ρcₚ the conduction equation reads
function derived!(m::Bound{<:ConductingSolid})
    (; rho, cp, kappa) = m.params
    evaluate!(m.rho, rho, m)
    evaluate!(m.cp, cp, m)
    evaluate!(m.k, kappa, m)
    kappa isa Real || interpolate_harmonic!(mesh(m.region), m.kf, m.k)
    _capacity!(m.rhocp, rho, cp, m)
end
_capacity!(rhocp, ::Real, ::Real, m) = nothing
function _capacity!(rhocp, _, _, m)
    (; rho, cp) = m
    foreach_cell(rhocp) do i
        @inbounds rhocp[i] = rho[i]*cp[i]
    end
end

# NEW SECTION: pointwise answers

_R(m::IdealGas) = m.cp*(1 - 1/m.gamma)
density(m::IdealGas, p, T) = p/(_R(m)*T)
psi(m::IdealGas, T) = 1/(_R(m)*T)
enthalpy(m::IdealGas, T) = m.cp*T
temperature(m::IdealGas, h) = h/m.cp
specific_heat(m::IdealGas, T) = m.cp
sound_speed(m::IdealGas, p, T) = sqrt(m.gamma*_R(m)*T)
enthalpy(m::ConductingSolid, T) = antiderivative(m.cp, T)
temperature(m::ConductingSolid, h, guess=300.0) = inverse_antiderivative(m.cp, h, oftype(h, guess))
specific_heat(m::ConductingSolid, T) = value_at(m.cp, (T,), 1)

# the bound material of an algorithm, whose properties its start reads
material(solver::Bound) = _material(solver.models...)
_material(m::Bound{<:AbstractMaterial}, ms...) = m
_material(m, ms...) = _material(ms...)
_material() = nothing

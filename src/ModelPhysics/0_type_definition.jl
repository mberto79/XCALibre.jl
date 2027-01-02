export Physics, declare
export AbstractTimeModel
export Transient, Steady

"""
    Physics(; time, domain, flow=nothing, material=nothing, turbulence=nothing, energy=Isothermal(),
        sources=(;), models=())

What is modelled in one region, as parameters only: the `Simulation` creates the fields at bind.

- `time`: `Steady()` or `Transient()`.
- `domain`: the mesh, on its backend.
- `flow`: `Incompressible()`, `WeaklyCompressible()`, `Compressible()`, `VOF(...)`, `DriftFlux(...)`,
  `EFM(...)`, `PrescribedMotion(...)` (a moving solid); none for a solid or a fluid at rest.
- `material`: `Newtonian(...)`, `IdealGas(...)`, `ConductingSolid(...)`, `TwoPhaseMixture(...)`.
- `turbulence`: `KOmega()`, `KOmegaSST()`, `Smagorinsky()`, ...; laminar when omitted.
- `energy`: `Isothermal()`, `SensibleEnthalpy(Tref=...)`, `InternalEnergy(Tref=...)`, `TotalEnergy()`, `Conduction()`.
- `sources`: field name => tuple of sources (`U = (RotatingZone(...),)`, `T = (heater,)`), added to the equation of
  that field; see `?AbstractSource`.
- `models`: other physics, each following the model contract (`?AbstractModel`).

`structure` (solid mechanics) and per-phase `turbulence` and `energy` are reserved: bind refuses them until a
structural model and a formulation with phases exist.
"""
struct Physics{T,Fl,Ma,Tu,E,S,Mo,D}
    time::T
    flow::Fl
    material::Ma
    turbulence::Tu
    energy::E
    sources::S
    models::Mo
    domain::D
end
Adapt.@adapt_structure Physics

function Physics(; time, domain, flow=nothing, material=nothing, turbulence=nothing, energy=Isothermal(), sources=(;),
        models=(), structure=nothing, kwargs...)
    structure === nothing || throw(ArgumentError("`structure` is reserved: XCALibre has no structural model yet"))
    any(x -> x isa NamedTuple, (turbulence, energy)) && throw(ArgumentError(
        "per-phase `turbulence` and `energy` are reserved: no multiphase formulation with phases exists yet; give one model"))
    isempty(kwargs) || throw(ArgumentError("Physics takes no $(join(keys(kwargs), ", ")): give `flow` and `material` " *
        "(0.7 `fluid`, `solid`, `momentum`; see docs/src/migration_0.8.md)"))
    Physics(time, flow, material, turbulence, energy, map(_tuple, sources), Tuple(models), domain)
end
_tuple(s::Tuple) = s
_tuple(s) = (s,)
# of the user, then of the models in their order
Simulate.case_sources(m::Physics) = foldl(m.models; init=m.sources) do all, model
    given = map(_tuple, ModelFramework.sources(ModelFramework.params(model), m))
    merge(all, NamedTuple(k => (get(all, k, ())..., given[k]...) for k ∈ keys(given)))
end
Simulate.source_keys(m::Physics, name) =
    !isnothing(m.flow) && name === continuity_variable(ModelFramework.params(m.flow)) ? (name, :continuity) : (name,)
function Simulate.ddt_correction_of(m::Physics, name, memory)
    asked = name === :U && !isnothing(m.flow) ? ddt_correction(ModelFramework.params(m.flow), m) : nothing
    isnothing(asked) ? nothing : (; asked..., memory=@something(memory, default_flux_memory(ModelFramework.params(m.turbulence))))
end

abstract type AbstractTimeModel end

"""
    Transient

Transient model for Physics model API.

### Examples
- `Transient()`
"""
struct Transient <: AbstractTimeModel end
Adapt.@adapt_structure Transient

"""
    Steady

Steady model for Physics model API.

### Examples
- `Steady()`
"""
struct Steady <: AbstractTimeModel end
Adapt.@adapt_structure Steady

# NEW SECTION: declared physics

"""
    declare(physics)

The physics with each part's declared fields allocated on its domain (`Declared`), its inputs in SI; what a
region holds.
"""
function declare(physics::Physics)
    m = in_si(physics)
    Physics(m.time, _declare(m.flow, m.domain), _declare(m.material, m.domain),
        _declare(_turbulence(m.turbulence, m.flow), m.domain), _declare(_energy(m.energy, m.flow, m.material), m.domain), m.sources,
        map(x -> _declare(x, m.domain), m.models), m.domain)
end

# the parts of a description in SI; the mesh is in SI already
in_si(m::Physics) = Physics(m.time, map((m.flow, m.material, m.turbulence, m.energy, m.sources, m.models),
    ("flow", "material", "turbulence", "energy", "sources", "models")) do part, n
    to_si(part, nothing, "the $n")
end..., m.domain)
_declare(::Nothing, mesh) = nothing
_declare(d::Declared, mesh) = d
_declare(x, mesh) = Declared(x, mesh)
_turbulence(::Nothing, ::Nothing) = nothing
_turbulence(::Nothing, flow) = Laminar() # the closure the flow asks for `nutf`
_turbulence(t, flow) = t

Base.show(io::IO, model::Physics) = print(io, "Physics(", join(("$k=$(_name(getfield(model, k)))"
    for k ∈ (:time, :flow, :material, :turbulence, :energy) if getfield(model, k) !== nothing), ", "), ")")
_name(x::Declared) = _name(x.params)
_name(x) = nameof(typeof(x))

# the fields of the parts of declared `model`, by name (what its region holds)
physics_fields(model::Physics) = merge((;), map(_part_fields, ModelFramework.model_parts(model))...)
ModelFramework.model_parts(m::Physics) = filter(!isnothing, (m.material, m.flow, m.turbulence, m.energy, m.models...))
function _part_fields(part)
    names = filter(n -> getproperty(part, n) isa Union{AbstractField,ConstantScalar}, propertynames(part))
    NamedTuple{names}(map(n -> getproperty(part, n), names))
end

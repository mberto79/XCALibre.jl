export AbstractModel, FieldSpec, work_field, face_values, ScalarSpec, PatchFieldSpec, Bound, SI, Like, to_si, sources, ProportionalTo
export AbstractSlot, BeforeFlow, AfterPhase, AfterCorrection, AfterFlow, Every, At, Scoped, lagged

# NEW SECTION: dimensions

"""
    SI

The SI dimensions fields and parameters declare (`FieldSpec(ScalarField; units=SI.specific_energy)`):
`SI.Dimension(mass, length, time, temperature)` exponents, held as a value, and named constants
(`velocity`, `pressure`, `kinematic_pressure`, `density`, `kinematic_viscosity`, `specific_heat`, ...).
Numbers inside XCALibre are SI; dimensions label outputs and check inputs.
"""
module SI
struct Dimension
    exponents::NTuple{7,Int} # kg m s K mol A cd, OpenFOAM's order
end
Dimension(m, l, t, θ=0) = Dimension((m, l, t, θ, 0, 0, 0))
const dimensionless = Dimension(0, 0, 0)
const distance = Dimension(0, 1, 0)
const frequency = Dimension(0, 0, -1)
const time = Dimension(0, 0, 1)
const velocity = Dimension(0, 1, -1)
const temperature = Dimension(0, 0, 0, 1)
const density = Dimension(1, -3, 0)
const pressure = Dimension(1, -1, -2) # also an energy per volume
const specific_energy = Dimension(0, 2, -2)
const kinematic_pressure = specific_energy
const kinematic_viscosity = Dimension(0, 2, -1)
const dynamic_viscosity = Dimension(1, -1, -1)
const molar_mass = Dimension((1, 0, 0, 0, -1, 0, 0))
const specific_heat = Dimension(0, 2, -2, -1)
const conductivity = Dimension(1, 1, -3, -1)
const volume_flux = Dimension(0, 3, -1)
const mass_flux = Dimension(1, 0, -1)
const surface_tension = Dimension(1, 0, -2)
const heat_flux = Dimension(1, 0, -3)
const acceleration = Dimension(0, 1, -2)
const force = Dimension(1, 1, -2)
const power = Dimension(1, 2, -3)
const area = Dimension(0, 2, 0)
const thermal_expansion = Dimension(0, 0, 0, -1)
const heat_capacity = Dimension(1, 2, -2, -1)
const heat_transfer_coefficient = Dimension(1, 0, -3, -1)

Base.:^(d::Dimension, n::Integer) = Dimension(d.exponents .* n)
Base.:*(a::Dimension, b::Dimension) = Dimension(a.exponents .+ b.exponents)
Base.:/(a::Dimension, b::Dimension) = Dimension(a.exponents .- b.exponents)
const symbols = ("kg", "m", "s", "K", "mol", "A", "cd")
const names = (force => "N", force*distance => "N*m", pressure => "Pa", power => "W")
# named (N, Pa), else base units as a fraction: `m^2/s`, `kg/(m*s)`
function Base.show(io::IO, d::Dimension)
    d == dimensionless && return print(io, "-")
    i = findfirst(n -> n[1] == d, names)
    i === nothing || return print(io, names[i][2])
    part(sign) = [abs(e) == 1 ? s : "$s^$(abs(e))" for (s, e) ∈ zip(symbols, d.exponents) if sign*e > 0]
    num, den = part(1), part(-1)
    print(io, isempty(num) ? "1" : join(num, "*"), isempty(den) ? "" : length(den) == 1 ? "/$(only(den))" : "/($(join(den, "*")))")
end

# a difference of `dimension` (a temperature difference): no affine units (°C, °F)
struct Difference
    dimension::Dimension
end
const temperature_difference = Difference(temperature)
# the dimension a value is measured in, also of a difference
dimension(d) = d
dimension(d::Difference) = d.dimension

# the dimension of field `name` (of the field a boundary or initial value is given for when `nothing`) times `factor`
struct OfField
    factor::Dimension
    name::Union{Nothing,Symbol}
end
const of_field = OfField(dimensionless, nothing)
of(name::Symbol) = OfField(dimensionless, name)
Base.:/(f::OfField, d::Dimension) = OfField(f.factor/d, f.name)
end

# NEW SECTION: inputs in SI

# the bind of one simulation: `strict_units`, the dimension of each field by name, and the absolute temperatures
# given, name => with units, for the warning when some have units and others not
struct UnitBind
    strict::Bool
    fields::Dict{Symbol,Union{Nothing,SI.Dimension}}
    temperatures::Vector{Pair{String,Bool}}
end
UnitBind(strict=false) = UnitBind(strict, Dict{Symbol,Union{Nothing,SI.Dimension}}(), Pair{String,Bool}[])
# the bind of one region of a simulation: field dimensions of its own
UnitBind(b::UnitBind) = UnitBind(b.strict, Dict{Symbol,Union{Nothing,SI.Dimension}}(), b.temperatures)
const UNIT_BIND = ScopedValue(UnitBind())
# outside a bind nothing is logged
log_temperature(name, with_units) = (b = UNIT_BIND[]; b === UNIT_BIND.default || push!(b.temperatures, name => with_units); nothing)

# a default in SI, which `strict_units` does not ask units of
struct InSI{T}
    value::T
end
# a number wherever one is read before bind (an equation's runtime, a condition bound to a mesh)
(::Type{T})(x::InSI) where T<:Real = T(x.value)
Base.convert(::Type{T}, x::InSI) where T<:Number = convert(T, x.value)

# true for a Unitful quantity with units (XCALibreUnitfulExt)
has_units(x) = false
has_units(x::Union{Tuple,AbstractArray}) = any(has_units, x)
has_units(x::AbstractArray{<:Real}) = false
# the SI dimension of a quantity (XCALibreUnitfulExt), `nothing` for a bare number
si_dimension(x) = nothing
# SI value `x` of `dimension` as a quantity (XCALibreUnitfulExt)
with_units(x, d) = throw(ArgumentError("quantities need Unitful: `using Unitful`"))

"""
    to_si(x, dimension, name)

`x` in SI: a bare number is SI already; a quantity (`using Unitful`) is checked against `dimension` and converted
to SI in `Float64`, element-wise in a vector; an object converts each parameter its type declares in `units`; a
mismatch is an error that names the input `name`. `dimension` is an `SI.Dimension`, `SI.Difference` or `nothing`
(none declared: a quantity is an error). A simulation converts every input when it binds.
"""
to_si(x, d, name) = _walk(x, d, name)
function to_si(x::Real, d, name)
    absolute = d == SI.temperature
    absolute && log_temperature(name, false)
    D = SI.dimension(d)
    # zero is zero in any unit but an absolute temperature
    UNIT_BIND[].strict && D isa SI.Dimension && D != SI.dimensionless && (!iszero(x) || absolute) &&
        throw(ArgumentError("strict_units: give $name with units, in $D (e.g. `$x*u\"$D\"`)"))
    x
end
function to_si(x::Union{Tuple,AbstractArray}, d, name)
    has_units(x) && !all(has_units, x) && throw(ArgumentError(
        "$name mixes quantities and bare numbers: give every component with units, e.g. `[10, 0, 0]u\"m/s\"`"))
    map(v -> to_si(v, d, name), x)
end
to_si(x::AbstractArray{<:Real}, d, name) = (foreach(v -> to_si(v, d, name), x); x)
to_si(x::NamedTuple, d, name) = map(v -> to_si(v, d, name), x)
to_si(x::InSI, d, name) = x.value

_resolved(d, field) = d
_resolved(f::SI.OfField, field) = (D = f.name === nothing ? field : get(UNIT_BIND[].fields, f.name, nothing);
    D === nothing ? nothing : D*f.factor)

# the parameters a type declares in its dimension (`SI.of_field`: `field`), the others searched for objects that declare
function _walk(obj::T, field, name) where T
    isstructtype(T) && all(i -> isdefined(obj, i), 1:fieldcount(T)) || return obj
    declared = units(T)
    values = map(fieldnames(T)) do n
        v = getfield(obj, n)
        haskey(declared, n) ? to_si(v, _resolved(declared[n], field), "$name `$n`") : _nested(v, field, "$name `$n`")
    end
    all(i -> values[i] === getfield(obj, i), eachindex(values)) ? obj : ConstructionBase.constructorof(T)(values...)
end
_nested(v, field, name) = has_units(v) ? throw(ArgumentError("$name takes no units")) :
    isempty(units(typeof(v))) ? v : to_si(v, field, name)
_nested(v::Union{Tuple,NamedTuple}, field, name) = map(x -> _nested(x, field, name), v)

# warns when some absolute temperatures were given with units and others as bare numbers (read as K)
function warn_mixed_temperatures()
    t = UNIT_BIND[].temperatures
    any(last, t) && !all(last, t) && @warn "temperatures given both with and without units: the bare ones are read as K: " *
        join((n for (n, u) ∈ t if !u), ", ")
end

"""
    units(::Type)

The dimensions of the parameters of a model, boundary condition or other input by name
(`units(::Type{<:Newtonian}) = (nu=SI.kinematic_viscosity, ...)`), which `to_si` converts quantities to when the
simulation binds; `SI.of_field` is the dimension of the field a value is given for, `SI.of(:p)` that of field `p`,
`SI.temperature_difference` a temperature difference. A parameter not listed takes no units. Default none.
"""
units(::Type) = (;)

# NEW SECTION: declarations of what a component owns (the registry kinds)

"""
    FieldSpec(F; solved=true, bounds=nothing, output, predicted=true, units=nothing, range=nothing, of=nothing, restart=false)

Declares a field a model or algorithm owns, in `fields(model)`: `F` is its type (`ScalarField`,
`VectorField`, `FaceScalarField`, ...), and so its location; `solved=false` for a field derived from
the solved ones (`nut`); `bounds` as the `bounds` of its equation; `output` whether it is written with the
results, by default a field of cell or node values but not a constant or a face field; `predicted=false` saves the prediction of a field recomputed before it is read (a gradient
buffer); `units`, the SI dimensions written with it; `range = (lo, hi)` the values a predicted scalar must lie in
(`(-Inf, Inf)` for a signed scalar that crosses zero; by default it keeps the sign of its old level and is not zero, or
keeps that level); `of=:U`, a face field that holds the values of the cell field `U` at the faces, which the framework keeps
current; `restart=true`, a field that is not solved but whose last value the next step reads (a rate, a velocity it relaxes from). The simulation allocates the field at bind.
"""
struct FieldSpec{F,B,U,R}
    solved::Bool
    bounds::B
    output::Bool
    predicted::Bool
    units::U
    range::R
    of::Union{Nothing,Symbol}
    restart::Bool
end
FieldSpec(F::Type; solved::Bool=true, bounds=nothing, output::Bool=writable(F), predicted::Bool=true, units=nothing,
    range=nothing, of=nothing, restart::Bool=false) = FieldSpec{F,typeof(bounds),typeof(units),typeof(range)}(solved, bounds, output, predicted, units, range, of, restart)
# written with the results by default: the fields of cell or node values; a constant or a face field is not
writable(F::Type) = true
writable(::Type{<:Union{ConstantScalar,FaceScalarField,FaceVectorField}}) = false

"""
    work_field(F; units=nothing, restart=false)
    face_values(F, name; units=nothing)

A field a component computes and reads itself (a property, a face value, a work array): not solved, not
written, not predicted. `face_values`: that of the cell field `name` at the faces, `Uf=face_values(FaceVectorField, :U)`, which the framework keeps current.
"""
work_field(F::Type; units=nothing, of=nothing, restart=false) = FieldSpec(F; units, solved=false, output=false, predicted=false, of, restart)
face_values(F::Type, name::Symbol; units=nothing) = work_field(F; units, of=name)

"""
    Like{name}

The field type of `FieldSpec(Like{:U})`: that of the region's field `name`, with its dimensions when the
declared field is written (a monitor's average of `U`).
"""
struct Like{name} end

"""
    ScalarSpec(T=Float64)

Declares a named value a model owns that is not a field (a number, an `SVector`): the registry holds
it by name, BCs, sources, monitors and models read it through `dependencies`, and checkpoints keep it.
The owner writes it with `set!(m.name, value)`; kernels read it as a plain number.
"""
struct ScalarSpec{T} end
ScalarSpec(T::Type=Float64) = ScalarSpec{T}()

"""
    PatchFieldSpec(patch, T=Float64)
    PatchFieldSpec(patches, T=Float64)

Declares face data a model owns on the faces of one boundary patch (a radiative heat flux on a wall):
a vector with one value per face of `patch`, held by name in the registry. A component gives the patches it faces,
`(:gas => :liner, :disc => :rim)`, and has a vector for each.
"""
struct PatchFieldSpec{T,P}
    patch::P
end
PatchFieldSpec(patch, T::Type=Float64) = PatchFieldSpec{T,typeof(patch)}(patch)

# a named value: one number for every rank, read in kernels as the number
mutable struct NamedValue{T}
    value::T
end
Base.getindex(v::NamedValue) = v.value
"""
    set!(v::NamedValue, x)

Writes the named value `v` (declared with `ScalarSpec`).
"""
set!(v::NamedValue{T}, x) where T = (v.value = convert(T, x); v)
Adapt.adapt_structure(to, v::NamedValue) = v.value
checkpoint_state(v::NamedValue) = (; value=v.value)
restore_state!(v::NamedValue, data::NamedTuple) = (v.value = data.value; nothing)

"""
    allocate(spec, mesh)

The storage a declaration asks for on `mesh`, in the float type of the mesh: the protocol of each
registry kind (`FieldSpec`, `ScalarSpec`, `PatchFieldSpec`).
"""
allocate(::FieldSpec{F}, mesh) where F = F(mesh)
allocate(::ScalarSpec{T}, mesh) where T = NamedValue(zero(_value_type(T, mesh)))
allocate(s::PatchFieldSpec{T}, mesh) where T = KernelAbstractions.zeros(_get_backend(mesh), _value_type(T, mesh), length(patch_ids(mesh, s.patch)))
# Float64 and an SVector without its element type take the value type of the simulation
_value_type(::Type{Float64}, mesh) = value_type(mesh)
_value_type(::Type{SVector{N}}, mesh) where N = SVector{N,value_type(mesh)}
_value_type(::Type{T}, mesh) where T = T

# NEW SECTION: the model contract

"""
    AbstractModel

Supertype of models (turbulence, energy, user models). A model is a parameter struct, plain data,
and implements:

- `fields(model)`: what it owns, as `name = FieldSpec(...)` (or `ScalarSpec`, `PatchFieldSpec`).
- `dependencies(model)` (optional): the registry names it reads from other components; `grad(:φ)` gives the bound
  gradient of φ (shared with every reader, each of which calls `refresh!` before it reads it).
- `setup(model, state)` (optional): equations, operators and work arrays, built once; a `NamedTuple`.
- `update!(model)`: once per outer iteration, at its slot; `model` is a `Bound`.
- `derived!(model)` (optional): its derived fields from the solved ones; also at start-up. `advanced!(model)` (optional):
  the same after a midpoint step advanced the solved fields.
- `linearise!(model)`, `solved!(model)` (optional): for a model whose equation an interface solves together with that of
  another region.
- `sources(model, physics)` (optional): the sources it gives to the equations of other components.
- `units(::Type)`, `slot(model)`, `max_dt(model)`, `checkpoint_state`/`restore_state!`, `begin_step!(model)` and
  `residuals(model)` (optional).

`XCALibre.Testing.test_model` checks a model; `docs/templates/model_template.jl` is a starting point.
"""
abstract type AbstractModel end
Base.broadcastable(m::AbstractModel) = Ref(m) # one for every index of a formula

"""
    fields(component)

The fields and named values a model or algorithm owns, as `(name = FieldSpec(...), ...)`. Default none.
"""
fields(component) = (;)

"""
    dependencies(component)

The registry names a component reads from others: `(:U, :rho)`, or `(Uf = :U, ...)` to read one under
another name, `(gT = grad(:T),)` for the cell gradient of a field, bound once and shared with every reader (sources
and models). Define it on the type, or on the instance when the inputs depend on parameters. Default none.
"""
dependencies(component) = dependencies(typeof(component))
dependencies(::Type) = ()

"""
    setup(component, state)

Builds the equations, operators and work arrays of a component, once, and returns them as a
`NamedTuple`. `state` holds the region and the component's own and declared fields by name.
"""
setup(m::AbstractModel, state) = (;)


"""
    derived!(model)

Sets the derived fields of a bound model (`nut`) from its solved ones. Called by `update!` and, at
start-up, by the driver. Default: nothing.
"""
derived!(model) = nothing

"""
    linearise!(component)

Brings the coefficients of the equation of a bound model or algorithm to its current unknown, before an interface assembles it
once more, to solve it together with that of another region. Default: nothing.
"""
linearise!(component) = nothing

"""
    solved!(model)

What follows each solve of the equation of a bound model, by itself or with that of another region: limits, the quantities its
unknown gives (`T` from an enthalpy). Returns whether the equation, linear about the values it was assembled at, holds at the
new ones; `false` asks for one more solve. Default: `true`.
"""
solved!(model) = true

"""
    advanced!(component)

The derived fields after a midpoint step (`CrankNicolson`, `GeneralizedAlpha`) advanced the solved ones to tⁿ⁺¹.
Default: `derived!(component)`.
"""
advanced!(component) = derived!(component)

"""
    start!(component)

What the first iteration reads, from the fields the case gave: an algorithm's first flux and gradients; a model's fields
that follow from its given ones (`he` from `T`). Called by the driver on the first run of a simulation and after
`rebind!`, the models' before the algorithm's; a later run continues from the state the last one left. Optional; the
default does nothing.
"""
start!(component) = nothing

"""
    begin_step!(model)

Once per time step, before the first outer pass: for state of a model that is not a registry field.
Default: nothing.
"""
begin_step!(model) = nothing

"""
    residuals(component)

Normalised residuals, as a `NamedTuple`, of an algorithm or model that solves no `Equation`. They
are logged and tested by `Converged()` with the solved equations. Default `(;)`.
"""
residuals(component) = (;)

"""
    sources(model, physics)

The sources a model gives to the equations of other components, as `Physics(sources=...)` takes them:
`sources(::MyHeater, physics) = (T=ProportionalTo(:q),)`. The user then lists the model alone. Default `(;)`.
"""
sources(model, physics) = (;)

"""
    ProportionalTo(field, c=1.0)

The explicit source `c φ` of a cell scalar field `φ` of the region, by name: what a model computes, fed to an equation.
"""
struct ProportionalTo{name,T} <: AbstractSource
    field::Val{name}
    c::T
end
ProportionalTo(field::Symbol, c=1.0) = ProportionalTo(Val(field), c)
dependencies(::Type{<:ProportionalTo{name}}) where name = (field=name,)
@inline source(s::ProportionalTo, cell, data, step) = (q = data.field[cell]; (oftype(q, s.c)*q, zero(q)))

"""
    max_dt(model)

The largest time step a bound model allows (a moving heat source, a fast reaction), held with a fixed
`dt` too; every rank's limit is reduced. Optional: a model without it does not limit the step.
"""
function max_dt end

# NEW SECTION: bound components

# mutable: held and passed by reference, as inline copies of large immutables make native compilation superlinear
"""
    Bound{A}

A bound model or algorithm: `.params` (the parameter struct, coefficients in the value type of the
simulation), `.region` (mesh, clock), its own and declared fields by name and every object its `setup`
returned, as properties.
"""
mutable struct Bound{A,N<:NamedTuple,R}
    const params::A
    const parts::N
    const region::R
    const cache::IdDict{Any,Any} # what the places of its code keep: formulas, fields made with `similar`, things made `once`
end
Bound(params, parts, region) = Bound(params, parts, region, IdDict{Any,Any}())
nonvalue(@nospecialize(T::Type{<:Bound})) = true

@inline function Base.getproperty(b::Bound, s::Symbol)
    s === :params && return getfield(b, :params)
    s === :region && return getfield(b, :region)
    s === :cache && return getfield(b, :cache)
    getproperty(getfield(b, :parts), s)
end
Base.hasproperty(b::Bound, s::Symbol) = s ∈ (:params, :region) || haskey(getfield(b, :parts), s)
Base.propertynames(b::Bound) = (:params, :region, keys(getfield(b, :parts))...)
Base.show(io::IO, b::Bound) = print(io, "Bound{", nameof(typeof(b.params)), "}(",
    join(keys(getfield(b, :parts)), ", "), ")")

"""
    update!(model::Bound{<:MyModel})

One update of a bound model, at its slot, once per outer iteration. Required for a model.
"""
function update! end


"""
    params(model, T)

The parameter struct `model` with its floating-point coefficients converted to `T`, the value type of
the simulation: a `Float32` run stays `Float32` whatever literals the author wrote.
"""
function params(model, ::Type{T}) where T
    isstructtype(typeof(model)) && fieldcount(typeof(model)) > 0 || return model
    typeof(model).name.wrapper((_convert(T, getfield(model, f)) for f ∈ fieldnames(typeof(model)))...)
end
_convert(::Type{T}, x::AbstractFloat) where T = T(x) # integers (counts, flags) stay as they are
_convert(::Type{T}, x::SVector{N,<:AbstractFloat}) where {T,N} = SVector{N,T}(x)
_convert(::Type{T}, x::Union{Tuple,NamedTuple}) where T = map(v -> _convert(T, v), x)
_convert(::Type{T}, m::AbstractModel) where T = params(m, T)
_convert(::Type{T}, x) where T = _coefficients(x) ? params(x, T) : x # a law's coefficients (Sutherland) too
_coefficients(x) = isbits(x) && !(x isa Function) && fieldcount(typeof(x)) > 0 &&
    all(f -> getfield(x, f) isa AbstractFloat, fieldnames(typeof(x)))

# a model's parameters with the fields it declares allocated on a mesh: what `Physics(...)` holds until 0.8.0, so a
# case script initialises them before a simulation exists; the simulation adopts them
struct Declared{M,F<:NamedTuple}
    params::M
    fields::F
end
Adapt.adapt_structure(to, d::Declared) = Declared(adapt(to, getfield(d, :params)), adapt(to, getfield(d, :fields)))
to_si(d::Declared, D, name) = d # allocated from SI parameters
# the parameter struct of a model a case declared through `Physics(...)`
params(d::Declared) = d.params
params(m) = m
Declared(model, mesh) = (m = params(model, value_type(mesh)); c = constants(m);
    Declared(m, NamedTuple{keys(fields(m))}(map((n, s) -> _allocate(s, mesh, c, n), keys(fields(m)), values(fields(m))))))
_allocate(s, mesh, c, n) = allocate(s, mesh)
_allocate(::FieldSpec{ConstantScalar}, mesh, c, n) =
    haskey(c, n) ? ConstantScalar(value_type(mesh)(c[n])) : allocate(FieldSpec(ConstantScalar), mesh)

"""
    constants(component)

The values of the constant fields (`FieldSpec(ConstantScalar)`) a component declares, by name: a material's
`nu = 1e-5`. A constant it does not list is zero. Default none.
"""
constants(component) = (;)
@inline Base.getproperty(d::Declared, s::Symbol) = s === :params ? getfield(d, :params) : getproperty(getfield(d, :fields), s)
Base.hasproperty(d::Declared, s::Symbol) = s === :params || haskey(getfield(d, :fields), s)
Base.propertynames(d::Declared) = (:params, keys(getfield(d, :fields))...)
Base.show(io::IO, d::Declared) = show(io, d.params)

# NEW SECTION: slots

"""
    AbstractSlot

A point of an iteration where models are updated:

- `BeforeFlow()`: at the start of every outer pass, before the boundary data is prepared.
- `AfterPhase()`: once the volume fraction moved, in every pass of a two-phase algorithm.
- `AfterCorrection()`: at the end of every pass, when the fluxes satisfy continuity and the gradients are those of the
  corrected fields (energy, species).
- `AfterFlow()`: at the end of a time step or steady iteration (turbulence).
"""
abstract type AbstractSlot end
struct BeforeFlow <: AbstractSlot end
struct AfterPhase <: AbstractSlot end
struct AfterCorrection <: AbstractSlot end
struct AfterFlow <: AbstractSlot end

"""
    slot(model)
    slot(algorithm, model)

Where a model is updated: `slot(algorithm, model)`, which falls back to `slot(model)`, which falls back
to `AfterFlow()`.
"""
slot(model) = AfterFlow()
slot(algorithm, model) = slot(model)

# NEW SECTION: lagged reads

struct Lagged
    name::Symbol
end

"""
    lagged(name)

A read in `dependencies` that is one pass behind on purpose (`(T = lagged(:T),)`): the model reads the
same field, and bind does not warn that a model updated later in the pass solves it.
"""
lagged(name::Symbol) = Lagged(name)
registry_name(n::Symbol) = n
registry_name(l::Lagged) = l.name

# the dependencies of a component as `local name = registry name`
reads(component) = _pairs(dependencies(component))
_pairs(d::NamedTuple) = d
_pairs(d::Tuple) = NamedTuple{map(registry_name, d)}(d)

# NEW SECTION: modifiers

"""
    AbstractModifier <: AbstractModel

A model given with a modifier (`Every`, `At`, `Scoped`): it keeps the contract of its `model` and
changes one thing.
"""
abstract type AbstractModifier <: AbstractModel end
fields(w::AbstractModifier) = fields(w.model)
dependencies(w::AbstractModifier) = dependencies(w.model)
setup(w::AbstractModifier, state) = setup(w.model, state)
slot(w::AbstractModifier) = slot(w.model)
slot(algorithm, w::AbstractModifier) = slot(algorithm, w.model)
local_names(w::AbstractModifier, named) = local_names(w.model, named)
_inner(b::Bound{<:AbstractModifier}) = Bound(b.params.model, getfield(b, :parts), b.region, b.cache)
derived!(b::Bound{<:AbstractModifier}) = derived!(_inner(b))
advanced!(b::Bound{<:AbstractModifier}) = advanced!(_inner(b))
update!(b::Bound{<:AbstractModifier}) = update!(_inner(b))
linearise!(b::Bound{<:AbstractModifier}) = linearise!(_inner(b))
solved!(b::Bound{<:AbstractModifier}) = solved!(_inner(b))
begin_step!(b::Bound{<:AbstractModifier}) = begin_step!(_inner(b))
start!(b::Bound{<:AbstractModifier}) = start!(_inner(b))
residuals(b::Bound{<:AbstractModifier}) = residuals(_inner(b))
step_limits(b::Bound{<:AbstractModifier}) = step_limits(_inner(b))
sources(w::AbstractModifier, physics) = sources(w.model, physics)

# whether a bound model updates at this pass (an `Every` model only on its steps)
due(b::Bound) = true
due(b::Bound{<:AbstractModifier}) = due(_inner(b))

# the name of a model in messages and in describe(sim): a modifier shows the model it wraps
model_name(m) = string(nameof(typeof(m)))
model_name(w::AbstractModifier) = model_name(w.model)
_nested(w::AbstractModifier, field, name) = to_si(w, field, name) # a modifier in a modifier

# the bound models that limit the time step: those with a `max_dt` method
step_limits(m::Bound) = hasmethod(max_dt, Tuple{typeof(m)}) ? (m,) : ()

# the fields of a model under the names its code uses (a scoped model registers others)
local_names(model, named) = named

"""
    Every(n, model)

Updates `model` on every `n`-th outer iteration of a steady run, or every `n`-th time step of a
transient run (on every pass of that step); the count comes from the clock, so a restart keeps it.
"""
struct Every{M} <: AbstractModifier
    n::Int
    model::M
    Every(n::Integer, model::M) where M = n ≥ 1 ? new{M}(n, model) :
        throw(ArgumentError("Every(n, model) takes n ≥ 1, got $n"))
end
due(b::Bound{<:Every}) = b.region.clock.step % b.params.n == 0 && due(_inner(b))

"""
    At(slot, model)

Updates `model` at `slot` (`BeforeFlow()`, `AfterPhase()`, ...) instead of the slot it declares, in
this case only. The algorithm must call that slot.
"""
struct At{S<:AbstractSlot,M} <: AbstractModifier
    slot::S
    model::M
end
slot(a::At) = a.slot
slot(algorithm, a::At) = a.slot

"""
    Scoped(scope, model; reads=())

`model` bound with the names it owns suffixed by `scope` (`k` → `k_water`), and the names in `reads`
read from the scoped fields (`U` → `U_water`); every other name it reads stays shared. Its code is
unchanged: it uses the local names, and so do the boundary conditions and sources of the fields it owns.
"""
struct Scoped{M,R<:Tuple} <: AbstractModifier
    scope::Symbol
    model::M
    reads::R
end
Scoped(scope::Symbol, model; reads=()) = Scoped(scope, model, Tuple(reads))
_scoped(s::Scoped, n::Symbol) = Symbol(n, :_, s.scope)
_scoped(s::Scoped, l::Lagged) = Lagged(_scoped(s, l.name))
fields(s::Scoped) = (f = fields(s.model); NamedTuple{map(n -> _scoped(s, n), keys(f))}(values(f)))
dependencies(s::Scoped) = map(d -> registry_name(d) ∈ s.reads ? _scoped(s, d) : d, reads(s.model))
local_names(s::Scoped, named) = local_names(s.model, NamedTuple{keys(fields(s.model))}(values(named)))

# the region name of `n` read by a part (BC, source) of a field `owner` owns: scoped as the owner's own reads
scoped_name(owner, n) = n
scoped_name(owner, l::Lagged) = Lagged(scoped_name(owner, l.name))
scoped_name(w::AbstractModifier, n::Symbol) = scoped_name(w.model, n)
scoped_name(s::Scoped, n::Symbol) = (m = scoped_name(s.model, n); m ∈ keys(fields(s.model)) || m ∈ s.reads ? _scoped(s, m) : m)

# what a scoped model feeds to other equations: its own fields, and the equations of the fields it reads, by their scoped names
function sources(s::Scoped, physics)
    given = sources(s.model, physics)
    NamedTuple{map(n -> scoped_name(s, n), keys(given))}(map(n -> _scoped_source(s, n, given[n]), keys(given)))
end
_scoped_source(s, equation, given::Tuple) = map(g -> _scoped_source(s, equation, g), given)
_scoped_source(s, equation, p::ProportionalTo{name}) where name = ProportionalTo(scoped_name(s, name), p.c)
_scoped_source(s, equation, formula::Pointwise) = scoped_name(s, formula)
# the reads of a source are scoped by the owner of its equation: in another's it cannot follow the scope
function _scoped_source(s, equation, given)
    haskey(fields(s.model), equation) || all(d -> scoped_name(s, d) === d, values(reads(given))) || throw(ArgumentError(
        "Scoped(:$(s.scope), $(model_name(s))): its source $(nameof(typeof(given))) of `$equation` reads a field the scope renames; give a ProportionalTo"))
    given
end

"""
    model_parts(models)

The parts of the case description `models` (`Physics`) whose fields a region holds. Default: none.
"""
model_parts(models) = ()
# the part of `models` that owns the field `name`, or `nothing`
field_owner(models, name::Symbol) = _owner(model_parts(models), name)
_owner(::Tuple{}, name) = nothing
_owner(ps::Tuple, name) = (p = params(first(ps)); haskey(fields(p), name) ? p : _owner(Base.tail(ps), name))

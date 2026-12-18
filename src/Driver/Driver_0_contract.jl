# the contract functions stay unexported: generic names (`setup`, `residuals`) would clash in case scripts
export AbstractAlgorithm

"""
    AbstractAlgorithm

Supertype of solution algorithms (`SIMPLE`, `PISO`, ...). An algorithm is a parameter struct with
its options and implements:

- `setup(algorithm, state)`: equations, operators and work arrays, built once; returns a `NamedTuple`.
- `start!(solver)` (optional): what the first iteration reads (first flux, gradients), on the first run.
- `iterate!(solver)`: one outer pass of the algorithm, with the models updated at their slots.
- `built_on(::Type{<:A})`: the part of `Physics` it solves (`:flow`, `:energy`, ...).
- `writes(::Type{<:A})` (optional): fields of other parts it writes; default `()`.
- `residuals(solver)` (optional): normalised residuals of an algorithm that calls no `solve!`.

`solver` is a `Bound{A}`: `solver.params` is the algorithm, the other properties are what `setup`
returned. The driver (`run!(sim)`) owns the loop, the clock, the log, stops and output.
"""
abstract type AbstractAlgorithm end

"""
    setup(algorithm, state)

Builds the equations, operators and work arrays of `algorithm`, once, and returns them as a
`NamedTuple`. Required.
"""
setup(a::AbstractAlgorithm, state) = throw(MissingMethodError(:setup, typeof(a),
    "Define `setup(algorithm::$(nameof(typeof(a))), state)` returning a NamedTuple of what `iterate!` uses."))

"""
    start!(solver)

Computes what the first iteration reads (first flux, gradients). Called by the driver on the first
run of a simulation and after `rebind!`; a later run continues from the state at the end of the last
iteration. Optional; the default does nothing.
"""
start!(solver::Bound) = nothing

"""
    iterate!(solver)

One outer pass of the algorithm. Required.
"""
iterate!(solver::Bound) = throw(MissingMethodError(:iterate!, typeof(solver.params),
    "Define `iterate!(solver::Bound{<:$(nameof(typeof(solver.params)))})`."))

"""
    built_on(::Type{<:AbstractAlgorithm})

The part of `Physics` an algorithm solves: `:flow`, `:energy`, `:structure`, or `nothing`.
"""
built_on(T::Type{<:AbstractAlgorithm}) = throw(MissingMethodError(:built_on, T,
    "Define `built_on(::Type{<:$(nameof(T))}) = :flow` (or `:energy`, `:structure`, `nothing`)."))

"""
    writes(::Type{<:AbstractAlgorithm})

Names of fields owned by another part of `Physics` that the algorithm writes. Default `()`.
"""
writes(::Type{<:AbstractAlgorithm}) = ()

"""
    slots(::Type{<:AbstractAlgorithm})

The slots an algorithm calls `update_models!` at. Default: none.
"""
slots(::Type{<:AbstractAlgorithm}) = ()

"""
    update_models!(solver, slot)

Updates the models whose slot is `slot`, in declared order. Called by the algorithm at each slot it supports.
"""
update_models!(solver::Bound, s::AbstractSlot) = _update!(s, solver.params, solver.models, solver.model_lags)

_update!(s, algorithm, ::Tuple{}, ::Tuple{}) = nothing
function _update!(s, algorithm, models::Tuple, lags::Tuple)
    m = first(models)
    slot(algorithm, m.params) === s && (lag!(first(lags)); update!(m))
    _update!(s, algorithm, Base.tail(models), Base.tail(lags))
end

first_pass(solver::Bound) = first_pass(solver.region.clock)
last_pass(solver::Bound) = last_pass(solver.region.clock)

"""
    default_algorithm(part, time)

The algorithm a part of `Physics` proposes for the time model `time`, or `nothing`.
"""
default_algorithm(part, time) = nothing

"""
    max_outer_loops(A::Type{<:AbstractAlgorithm})

The most outer passes per time step an algorithm supports (`Runtime(outer_loops=n)`), checked when
the simulation is built. Default: no limit; 1 for an algorithm that advances its own state on
each pass.
"""
max_outer_loops(::Type{<:AbstractAlgorithm}) = typemax(Int)

"""
    supports(A::Type{<:AbstractAlgorithm}, scheme)

Whether a transient algorithm accepts the time scheme `scheme` (an instance), checked when the
simulation is built. Every algorithm accepts `Euler()`; another scheme only where declared, e.g.
`supports(::Type{<:PISO}, ::CrankNicolson) = true`. A steady run refuses every scheme but
`SteadyState`, whatever the algorithm.
"""
supports(::Type{<:AbstractAlgorithm}, scheme) = false
supports(::Type{<:AbstractAlgorithm}, ::Union{SteadyState,Euler}) = true

"""
    output_fields(solver, fields)

The fields written with the results: `fields`, the `name => field` pairs marked on the region, in
order, by default. An algorithm adds work fields or fields derived at write time (the polar
velocity of `SIMPLE_MRF`). Optional.
"""
output_fields(solver::Bound, fields) = fields

# Internal until every framework operation is distributed (stage 10): whether an algorithm runs on a
# distributed mesh, and the models of the region that do not, as "the <name> <kind> model" strings
distributed_ready(::Type{<:AbstractAlgorithm}) = false
contract(::Type{<:AbstractAlgorithm}) = (required=(setup, iterate!, built_on), optional=(start!, writes, residuals,
    slots, update_models!, max_outer_loops, supports, output_fields, distributed_ready))
unready_models(A, models) = ()

# NEW SECTION: binding models

# the models of a region (today's Physics: its turbulence and energy models)
region_models(::Nothing) = ()

# a model bound on `region`: its declared fields (the region's, else allocated) and inputs by name, the old levels and predictions its fields
# take under the time scheme, then what its setup returns
function bind_model(model, region)
    own = fields(model)
    foreach(((n, spec),) -> region.declarations[n] = spec, pairs(own))
    mine = NamedTuple{keys(own)}(map(n -> haskey(region.fields, n) ? region.fields[n] : allocate(own[n], mesh(region)), keys(own)))
    deps = map(n -> registered(region, n, model), _named(dependencies(model)))
    lags = _lags!(region, own, mine)
    parts = setup(model, (; region, mine..., deps...))
    parts isa NamedTuple || throw(ArgumentError(
        "setup(::$(nameof(typeof(model))), state) must return a NamedTuple, got $(typeof(parts))"))
    named = merge(mine, deps)
    clash = filter(n -> haskey(named, n) && parts[n] !== named[n], keys(parts))
    isempty(clash) || throw(ArgumentError("setup(::$(nameof(typeof(model))), state) returns $(join(clash, ", ")), " *
        "also names of its fields or dependencies: give them other names"))
    m = Bound(model, merge(named, parts), region)
    predict!(region, (mine[n] for n ∈ keys(own) if _predicted(own[n]) && !own[n].solved)..., (l.lag => l.field for l ∈ lags)...)
    m, lags
end

# a registry entry by name: a field of the region or state marked with restart_data!
function registered(region, name, model)
    haskey(region.fields, name) && return region.fields[name]
    f = something(shared_field(region, name), restart_field(region, name), Some(nothing))
    isnothing(f) || return f
    throw(ArgumentError("$(nameof(typeof(model))) reads `$name`, which the region lacks; it has " *
        join(keys(region.fields), ", ")))
end

# under a time scheme with a predictor, a solved field's coefficients take its prediction (the lag) and its Time term
# the value at the step start (old)
function _lags!(region, specs, fields)
    p = predictor(time_scheme(region.numerics, true))
    lags = isnothing(p) ? () : Tuple((field=fields[n], lag=_like(fields[n], mesh(region)), old=_like(fields[n], mesh(region)))
        for n ∈ keys(specs) if _predicted(specs[n]) && specs[n].solved)
    append!(region.lagged, lags)
    lags
end
_like(::ScalarField, m) = ScalarField(m) # zero: no prediction before the second step
_predicted(s::FieldSpec) = s.predicted
_predicted(s) = false

function lag!(lags)
    foreach(lags) do l
        copyto!(l.old.values, l.field.values)
        @. l.field.values = ifelse(l.lag.values > 0, l.lag.values, l.old.values)
    end
end

# Internal hooks of the driver, overloaded by algorithms that need them until the driver builds the
# time-step control (stage 7).

# time step of the next step; `nothing` keeps the current one
step_dt(solver::Bound) = nothing
# the algorithm sets the clock time itself, inside its iteration (explicit solvers)
sets_time(solver::Bound) = false

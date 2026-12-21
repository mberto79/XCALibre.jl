# the contract functions stay unexported: generic names (`setup`, `residuals`) would clash in case scripts
export AbstractAlgorithm, ModelLoop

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
    accepts(::Type{<:AbstractAlgorithm}, part)

Whether an algorithm solves `part`, the part of `Physics` it is built on (`built_on`): `accepts(::Type{<:SIMPLE},
flow) = !compressible(flow)`. Checked when the simulation is built; the error lists the algorithms that do.
Default: yes.
"""
accepts(::Type{<:AbstractAlgorithm}, part) = true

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
function update_models!(solver::Bound, s::AbstractSlot)
    _update!(s, solver.params, solver.models)
    s === prepare_after(typeof(solver.params)) && prepare_boundaries!(solver.region)
    nothing
end

"""
    prepare_after(::Type{<:AbstractAlgorithm})

The slot after which the boundary data is prepared (`prepare!` of every BC), on every outer pass, so that
it follows the models updated before it: `BeforeFlow()` when the algorithm calls it. `nothing`: the driver
prepares it at the start of each pass.
"""
prepare_after(A::Type{<:AbstractAlgorithm}) = BeforeFlow() ∈ slots(A) ? BeforeFlow() : nothing

_update!(s, algorithm, ::Tuple{}) = nothing
function _update!(s, algorithm, models::Tuple)
    m = first(models)
    slot(algorithm, m.params) === s && due(m) && update!(m)
    _update!(s, algorithm, Base.tail(models))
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
order, by default. An algorithm adds work fields or fields derived at write time. Optional.
"""
output_fields(solver::Bound, fields) = fields

"""
    restart_flux(solver)

The face flux written with the results so that they restart the run exactly (`solver.mdotf`), `nothing`
for an algorithm without one. Optional; by default (`missing`) the results are no restart source.
"""
restart_flux(solver::Bound) = missing

# Internal until every framework operation is distributed (stage 10): whether an algorithm runs on a
# distributed mesh, and the models of the region that do not, as "the <name> <kind> model" strings
distributed_ready(::Type{<:AbstractAlgorithm}) = false
contract(::Type{<:AbstractAlgorithm}) = (required=(setup, iterate!, built_on), optional=(start!, writes, residuals,
    slots, update_models!, prepare_after, accepts, max_outer_loops, supports, output_fields, restart_flux, distributed_ready,
    courant_criteria, time_step_limits, explicit))
unready_models(A, models) = ()

# NEW SECTION: ModelLoop

"""
    ModelLoop()

The algorithm of a region whose physics is all in models (a standalone PDE, a passive scalar on a
given velocity): each pass updates every model at its slot, in slot order and then in declared order,
`AfterFlow()` included on every outer pass. The default when no part of `Physics` proposes an algorithm.
"""
struct ModelLoop <: AbstractAlgorithm end

const _SLOT_ORDER = (BeforeFlow(), AfterPhase(), AfterMomentum(), AfterFlow())
built_on(::Type{ModelLoop}) = nothing
slots(::Type{ModelLoop}) = _SLOT_ORDER
setup(::ModelLoop, state) = (;)
iterate!(solver::Bound{ModelLoop}) = foreach(s -> update_models!(solver, s), _SLOT_ORDER)
supports(::Type{ModelLoop}, ::Union{CrankNicolson,GeneralizedAlpha,BDF2}) = true
distributed_ready(::Type{ModelLoop}) = true
restart_flux(::Bound{ModelLoop}) = nothing

# NEW SECTION: binding models

# the models of a region (today's Physics: its turbulence and energy models)
region_models(::Nothing) = ()

# a model bound on `region`: its declared fields (the region's, else allocated) and inputs by name, then what its setup
# returns; under a time scheme with a predictor the driver predicts the fields it declares predicted
function bind_model(model, region)
    own = fields(model)
    for (n, spec) ∈ pairs(own)
        haskey(region.declarations, n) && throw(ArgumentError("$(model_name(model)) declares `$n`, which another model " *
            "of the region owns: give one of them a scope, Scoped(:name, model)"))
        region.declarations[n] = spec
    end
    mine = NamedTuple{keys(own)}(map(n -> haskey(region.fields, n) ? region.fields[n] : allocate(own[n], mesh(region)), keys(own)))
    deps = map(d -> _dependency(d, region, model), reads(model))
    foreach((f, spec) -> _predicted(spec) && predicted!(region, f, spec.range), mine, own)
    mine = local_names(model, mine)
    n = length(region.equations)
    parts = with(() -> setup(model, (; region, mine..., deps...)), BINDING => region)
    _check_every(model, view(region.equations, n+1:length(region.equations)))
    parts isa NamedTuple || throw(ArgumentError(
        "setup(::$(model_name(model)), state) must return a NamedTuple, got $(typeof(parts))"))
    named = merge(mine, deps)
    clash = filter(n -> haskey(named, n) && parts[n] !== named[n], keys(parts))
    isempty(clash) || throw(ArgumentError("setup(::$(model_name(model)), state) returns $(join(clash, ", ")), " *
        "also names of its fields or dependencies: give them other names"))
    name_parts!(region, parts)
    Bound(model, merge(named, parts), region)
end


# a model updated every n-th step would integrate its time derivative over one step of n
_check_every(model, equations) = nothing
_check_every(m::AbstractModifier, equations) = _check_every(m.model, equations)
_check_every(model::Every, equations) = any(_has_rate, equations) &&
    throw(ArgumentError("Every($(model.n), $(model_name(model.model))): its equations have a time derivative, which " *
        "it would integrate over one time step of $(model.n); update it every step"))
_has_rate(e) = (t = find_term(Time, e.eqn.model.terms); t !== nothing && !(ddt_scheme(t.type) isa SteadyState))

# a read of a field solved later in the same pass (a later slot, or later in declared order) sees the previous pass
_position(algorithm, models, i) = (something(findfirst(==(slot(algorithm, models[i].params)), slots(typeof(algorithm))), 0), i)
function _later_solver(algorithm, models, i, name)
    solves(j) = (s = get(fields(models[j].params), name, nothing); s isa FieldSpec && s.solved)
    j = findfirst(j -> solves(j) && _position(algorithm, models, j) > _position(algorithm, models, i), 1:length(models))
    isnothing(j) ? nothing : models[j]
end
behind(algorithm, models, i, d) = !isnothing(_later_solver(algorithm, models, i, registry_name(d)))

function warn_lagged_reads(algorithm, models)
    for (i, m) ∈ enumerate(models), d ∈ values(reads(m.params))
        d isa Lagged && continue
        o = _later_solver(algorithm, models, i, registry_name(d))
        a, b = model_name(m.params), isnothing(o) ? nothing : model_name(o.params)
        isnothing(o) || @warn "$a reads `$(registry_name(d))`, which $b solves later in the same pass: it sees the value of the " *
            "previous pass. Put $b first in `models=`, move a model with `At(slot, model)`, or declare the read " *
            "`lagged(:$(registry_name(d)))` in the dependencies of $a."
    end
end

# a dependency of a model: a registry entry, or the gradient of `grad(:φ)` (its owner's, else the one its readers share)
_dependency(d, region, model) = registered(region, registry_name(d), model)
_dependency(d::Equations.GradDescription{Symbol}, region, model) = first(Equations.dependency(d, region, Bindings(region), model))
function registered(region, name, model)
    f = lookup(region, name)
    isnothing(f) || return f
    throw(ArgumentError("$(model_name(model)) reads `$name`, which the region lacks; it has " *
        join(registry_names(region), ", ")))
end

_predicted(s::FieldSpec) = s.predicted
_predicted(s) = false

"""
    predicted(solver)

`field => range` pairs of what an algorithm reads explicitly from the flow state (the face flux, the effective
viscosity, the velocity gradient), predicted by the driver with the fields the models declare; `range` checks the
predicted values (`nothing`: they keep the sign of the old level; a vector is not checked). Default `()`.
"""
predicted(solver::Bound) = ()

"""
    constraints(solver)

The fields an algorithm solves as constraints rather than as states (incompressible pressure). Under a midpoint
time scheme each stays at tⁿ⁺ᵅᶠ from step to step and is written at tⁿ⁺¹ from its two last values there, so an
error of one step is not carried forward. Default `()`.
"""
constraints(solver::Bound) = ()

# Internal hooks of the driver, overloaded by algorithms that need them

# time step of the next step; `nothing` keeps the current one
step_dt(solver::Bound) = nothing

"""
    time_step_control(solver, mode)

The time-step control of a transient run, built by the driver at bind from the algorithm's
`courant_criteria` and `time_step_limits`, every model's `max_dt` and the runtime's `mode` (`Adaptive`,
`LocalTimeStepping` or `nothing`); `solver.dt_control`.
"""
time_step_control(solver, mode) = nothing
# the algorithm sets the clock time itself, inside its iteration (explicit solvers)
sets_time(solver::Bound) = false

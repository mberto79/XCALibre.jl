# the contract functions stay unexported: generic names (`fields`, `residuals`) would clash in case scripts
export AbstractAlgorithm, ModelLoop

"""
    AbstractAlgorithm

Supertype of solution algorithms (`SIMPLE`, `PISO`, ...). An algorithm is a parameter struct with
its options and implements:

- `fields(algorithm)`: the fields it owns beside those of the flow, `name => FieldSpec` (a face flux, a pressure correction).
- `start!(solver)` (optional): what the first iteration reads (first flux, gradients), on the first run.
- `iterate!(solver)`: the equations of one outer pass. The driver updates the models before and after it (`slots`).
- `derived!(solver)` (optional): what follows from the solved fields and the models at the end of a step (effective viscosity).
- `built_on(::Type{<:A})`: the part of `Physics` it solves (`:flow`, `:energy`, ...).
- `writes(::Type{<:A})` (optional): fields of other parts it writes; default `()`.
- `residuals(solver)` (optional): normalised residuals of an algorithm that calls no `solve!`.

Each is a function marked [`@maths`](@ref XCALibre.ModelFramework.@maths) whose signature names what it uses. The driver (`run!(sim)`) owns the loop, the clock, the log, stops and output.
"""
abstract type AbstractAlgorithm end

"""
    default_schemes(algorithm)

The schemes of the fields an algorithm or model solves where the case gives none, by name: `(alpha=Schemes(divergence=TVD(VanLeer())),)`. Default none.
"""
default_schemes(component) = (;)

"""
    iterate!(solver)

The equations of one outer pass of the algorithm. Required.
"""
iterate!(solver::Bound) = throw(MissingMethodError(:iterate!, typeof(solver.params),
    "Define `@maths function iterate!((; U, p)::$(nameof(typeof(solver.params))))`, with the names it uses."))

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

The slots the models of a region are updated at. The driver updates those of `BeforeFlow()`, `AfterCorrection()` and
`AfterFlow()`, the default, around `iterate!`; an algorithm that adds one calls `update_models!(solver, slot)` for it.
"""
slots(::Type{<:AbstractAlgorithm}) = (BeforeFlow(), AfterCorrection(), AfterFlow())

"""
    closes_pass(::Type{<:AbstractAlgorithm})

Whether each outer pass ends as a time step does, with the models at `AfterFlow()` and `derived!(solver)`, because the next
pass reads them. Default: `false`, only the last pass of a step.
"""
closes_pass(::Type{<:AbstractAlgorithm}) = false

"""
    update_models!(solver, slot)

Updates the models whose slot is `slot`, in declared order.
"""
update_models!(solver::Bound, s::AbstractSlot) = _update!(s, solver.params, solver.models)

_update!(s, algorithm, ::Tuple{}) = nothing
function _update!(s, algorithm, models::Tuple)
    m = first(models)
    slot(algorithm, m.params) === s && due(m) && updated!(m)
    _update!(s, algorithm, Base.tail(models))
end

# an update of a model, and what follows from it
function updated!(m)
    all_current!(m.region)
    update!(m)
    marked(update!, m) || _changed!(m)
    derived!(m)
    nothing
end
# is_maths reads the method tables: once per simulation
marked(f, b::Bound) = (T = typeof(unwrapped(b.params)); get!(() -> is_maths(f, T), b.region.cache, (is_maths, f, T))::Bool)
# a function not marked @maths may have written any field of its own
_changed!(m) = foreach(x -> x isa AbstractField && Fields.wrote!(x), values(getfield(m, :parts)))
function iterated!(solver)
    iterate!(solver)
    solver.params isa ModelLoop || marked(iterate!, solver) || (_changed!(solver); foreach(x -> x isa AbstractField && Fields.wrote!(x), values(solver.region.fields)))
end

first_pass(solver::Bound) = first_pass(solver.region)
last_pass(solver::Bound) = last_pass(solver.region)

"""
    default_algorithm(part, time)

The algorithm a part of `Physics` proposes for the time model `time`, or `nothing`.
"""
default_algorithm(part, time) = nothing

"""
    max_outer_loops(A::Type{<:AbstractAlgorithm})

The most outer passes per time step an algorithm supports (`Transient(outer_loops=n)`), checked when
the simulation is built. Default: no limit; 1 for an algorithm that advances its own state on
each pass.
"""
max_outer_loops(::Type{<:AbstractAlgorithm}) = typemax(Int)

"""
    supports(A::Type{<:AbstractAlgorithm}, scheme)

Whether an algorithm runs with the time scheme `scheme` (an instance), `SteadyState()` in a steady run, checked when the
simulation is built. By default it solves steady cases and transient ones with `Euler()`; a steady algorithm refuses that,
`supports(::Type{<:SIMPLE}, ::Euler) = false`, a transient one refuses `SteadyState`, and any other scheme is taken only where
declared, `supports(::Type{<:PISO}, ::CrankNicolson) = true`.
"""
supports(::Type{<:AbstractAlgorithm}, scheme) = false
supports(::Type{<:AbstractAlgorithm}, ::Union{SteadyState,Euler}) = true

"""
    pseudo_time(algorithm)

The [`LocalTimeStepping`](@ref) with which an algorithm marches a steady case in pseudo-time, or `nothing` (the default) for one
that iterates without a time derivative.
"""
pseudo_time(::AbstractAlgorithm) = nothing

"""
    output_fields(solver, fields)

The fields written with the results: `fields`, the `name => field` pairs marked on the region, in
order, by default. An algorithm adds work fields or fields derived at write time. Optional.
"""
output_fields(solver::Bound, fields) = fields

"""
    restart_flux(solver)

The face flux written with the results so that they restart the run exactly (`solver.flux`), `nothing`
for an algorithm without one. Optional; by default (`missing`) the results are no restart source.
"""
restart_flux(solver::Bound) = missing

contract(::Type{<:AbstractAlgorithm}) = (required=(iterate!, built_on), optional=(fields, default_schemes, start!, derived!, writes, residuals,
    slots, closes_pass, accepts, max_outer_loops, supports, output_fields, restart_flux,
    courant_criteria, time_step_limits, pseudo_time))

# NEW SECTION: ModelLoop

"""
    ModelLoop()

The algorithm of a region whose physics is all in models (a standalone PDE, a passive scalar on a
given velocity): each pass updates every model at its slot, in slot order and then in declared order,
`AfterFlow()` included on every outer pass. The default when no part of `Physics` proposes an algorithm.
"""
struct ModelLoop <: AbstractAlgorithm end

built_on(::Type{ModelLoop}) = nothing
slots(::Type{ModelLoop}) = (BeforeFlow(), AfterPhase(), AfterCorrection(), AfterFlow())
closes_pass(::Type{ModelLoop}) = true
iterate!(solver::Bound{ModelLoop}) = update_models!(solver, AfterPhase())
supports(::Type{ModelLoop}, ::PredictedScheme) = true
restart_flux(::Bound{ModelLoop}) = nothing

# NEW SECTION: binding models

# the models of a region
region_models(::Nothing) = ()

# the fields a component declares, held by the region, else allocated; under a time scheme with a predictor the driver predicts those it declares predicted
function own_fields!(component, region)
    own = fields(component)
    foreach((n, spec) -> declare!(region, n, spec, component), keys(own), values(own))
    mine = NamedTuple{keys(own)}(map(n -> @something(lookup(region, n), share!(region, n, allocate(own[n], domain(region)))), keys(own)))
    foreach((f, spec) -> _predicted(spec) && extrapolated!(region.history, f, spec.range), mine, own)
    foreach((n, spec) -> spec isa FieldSpec && spec.restart && restart_data!(region, n, mine[n]; oriented=mine[n] isa FaceScalarField), keys(own), values(own))
    foreach((n, s) -> get!(region.default_schemes, n, s), keys(default_schemes(component)), values(default_schemes(component)))
    mine
end
# a component bound on `region`: its fields `mine`, what its kind keeps beside them and what its signatures name
function bind_component(component, region, mine=own_fields!(component, region))
    b = Bound(component, merge(local_names(component, mine), beside(component, region)), region)
    Bound(component, merge(getfield(b, :parts), resolved(b)), region, b.cache)
end
beside(component, region) = (;)
# the first reading of its functions
define!(b::Bound) = (foreach(f -> is_maths(f, typeof(unwrapped(b.params))) && define!(f, b),
    (iterate!, update!, linearise!, solved!, derived!, advanced!, start!, begin_step!, residuals, max_dt, measure, table)); b)

# a model with its equations made
function define_model!(m::Bound)
    n = length(m.region.equations)
    define!(m)
    _check_every(m.params, view(m.region.equations, n+1:length(m.region.equations)))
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
# the names a model reads from others, those of the region
read_names(m) = Tuple(scoped_name(m, n) for n ∈ names_read(typeof(unwrapped(m))) if n !== :self)
behind(algorithm, models, i, name) = !isnothing(_later_solver(algorithm, models, i, name))

function warn_lagged_reads(algorithm, models)
    for (i, m) ∈ enumerate(models), n ∈ setdiff(read_names(m.params), map(n -> scoped_name(m.params, n), lagged(m.params)))
        o = _later_solver(algorithm, models, i, n)
        isnothing(o) && continue
        a, b = model_name(m.params), model_name(o.params)
        @warn "$a reads `$n`, which $b solves later in the same pass: it sees the value of the previous pass. Put $b first in `models=`, " *
            "move a model with `At(slot, model)`, or say that it is meant, `lagged(::$a) = (:$n,)`."
    end
end

_predicted(s::FieldSpec) = s.predicted
_predicted(s) = false

# Internal hooks of the driver, overloaded by algorithms that need them

# time step of the next step, landing on the time `target`; `nothing` keeps the current one
step_dt(solver::Bound, target) = nothing

"""
    time_step_control(solver, mode)

The time-step control of a transient run, built by the driver at bind from the algorithm's
`courant_criteria` and `time_step_limits`, every model's `max_dt` and what sets the step, `mode` (`Adaptive`,
`LocalTimeStepping` or `nothing`); `solver.dt_control`.
"""
time_step_control(solver, mode) = nothing

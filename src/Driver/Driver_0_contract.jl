# the contract functions stay unexported: generic names (`setup`, `residuals`) would clash in case scripts
export AbstractAlgorithm, Bound, AbstractSlot, BeforeFlow, AfterPhase, AfterMomentum, AfterFlow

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
    AbstractSlot

A point of an iteration where models are updated: `BeforeFlow()`, `AfterPhase()`,
`AfterMomentum()`, `AfterFlow()`. An algorithm calls `update_models!(solver, slot)` at each.
"""
abstract type AbstractSlot end
struct BeforeFlow <: AbstractSlot end
struct AfterPhase <: AbstractSlot end
struct AfterMomentum <: AbstractSlot end
struct AfterFlow <: AbstractSlot end

"""
    Bound{A}

A bound algorithm or model: `.params` (the parameter struct), `.region` (mesh, clock), and every
object its `setup` returned, as properties.
"""
struct Bound{A,N<:NamedTuple,R}
    params::A
    parts::N
    region::R
end
nonvalue(@nospecialize(T::Type{<:Bound})) = true

@inline function Base.getproperty(b::Bound, s::Symbol)
    s === :params && return getfield(b, :params)
    s === :region && return getfield(b, :region)
    getproperty(getfield(b, :parts), s)
end
Base.propertynames(b::Bound) = (:params, :region, keys(getfield(b, :parts))...)
Base.show(io::IO, b::Bound) = print(io, "Bound{", nameof(typeof(b.params)), "}(",
    join(keys(getfield(b, :parts)), ", "), ")")

struct MissingMethodError <: Exception
    f::Symbol
    T::Type
    hint::String
end
Base.showerror(io::IO, e::MissingMethodError) =
    print(io, "MissingMethodError: $(nameof(e.T)) does not implement `$(e.f)`. ", e.hint)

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
    residuals(solver)

Normalised residuals, as a `NamedTuple`, of an algorithm or model that solves no `Equation`. They
are logged and tested by `Converged()` with the solved equations. Default `()`.
"""
residuals(solver) = (;)

"""
    slots(::Type{<:AbstractAlgorithm})

The slots an algorithm calls `update_models!` at. Default: none.
"""
slots(::Type{<:AbstractAlgorithm}) = ()

"""
    update_models!(solver, slot)

Updates the models whose slot is `slot`. Called by the algorithm at each slot it supports.
"""
update_models!(solver::Bound, ::AbstractSlot) = nothing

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

# Internal hooks of the driver, overloaded by algorithms that need them until the driver builds the
# time-step control (stage 7).

# time step of the next step; `nothing` keeps the current one
step_dt(solver::Bound) = nothing
# the algorithm sets the clock time itself, inside its iteration (explicit solvers)
sets_time(solver::Bound) = false

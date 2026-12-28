export Configuration

"""
    Configuration(; algorithm=nothing, schemes=(;), solvers=(;), boundaries, initial=(;))

The numerics of a case: what the `Simulation` binds the `Physics` with.

- `algorithm`: `SIMPLE()`, `PISO()`, `CSIMPLE()`, ...; omitted, `default_algorithm(physics, time)` picks it.
- `schemes`: per field, `U = Schemes(divergence=Upwind(), ...)`; `default = Schemes(...)` is that of every field without its own.
- `solvers`: per solved field, `p = SolverSetup(...)`, and `default`.
- `boundaries`: per field, the conditions of every patch, `U = [Dirichlet(:inlet, v), Zerogradient(:outlet), ...]`;
  `Periodic(:top, :bottom)` couples a pair of patches.
- `initial`: per field, its value at the start: a number or vector, a function of the position `x -> ...`
  (`x::SVector{3}`), `Box(...)`, `Sphere(...)` or `PotentialFlow()`; unlisted fields start at zero.
  `initial = FromSimulation(sim)` starts from the fields of a finished simulation on the same mesh.

The temperature is `T` everywhere, whatever variable the energy model solves. An entry of `schemes` or `solvers` that nothing
in the case reads is an error.

# Example

```julia
config = Configuration(
    schemes = (default = Schemes(), U = Schemes(divergence=Upwind())),
    solvers = (default = SolverSetup(relax=0.7), p = SolverSetup(relax=0.3)),
    boundaries = (U = [Dirichlet(:inlet, [1.0, 0, 0]), Zerogradient(:outlet), Wall(:wall)], p = [...]),
    initial = (U = [1.0, 0, 0],),
)
```
"""
struct Configuration{A,SC,SL,I}
    algorithm::A
    schemes::SC
    solvers::SL
    boundaries # untyped: a case's conditions (closures, patch order) do not respecialise the driver and solvers
    initial::I
end
Adapt.@adapt_structure Configuration

function Configuration(; algorithm=nothing, schemes=(;), solvers=(;), boundaries, initial=(;), time=nothing, runtime=nothing,
        hardware=nothing, postprocess=nothing)
    time === nothing || throw(Removed08("Configuration(time=scheme)", "give `Simulation(model, config; time=Transient(scheme; dt, end_time))`"))
    runtime === nothing || throw(Removed08("Configuration(runtime=...)", "give `Simulation(model, config; time)`, `Steady(...)` or `Transient(...)`"))
    hardware === nothing || throw(Removed08("Configuration(hardware=...)",
        "put the mesh on the backend, `adapt(backend, mesh)`, and give `Simulation(model, config; workgroup)`"))
    postprocess === nothing || throw(Removed08("Configuration(postprocess=...)", "give `Simulation(model, config; monitors=(...))`"))
    Configuration(algorithm, schemes, solvers, boundaries, initial)
end

# NEW SECTION: the entries of a bound case

"""
    Settings(what, entries; alias=(;))

The `schemes` or `solvers` of a bound case by field name, `s.U` or `s[:U]`: a field without an entry has that of `default`, one
in `alias` that of the name the case knows it by (`he=:T`). `read` holds the entries that were read.
"""
struct Settings{E<:NamedTuple,A<:NamedTuple}
    what::Symbol
    entries::E
    alias::A
    read::Set{Symbol}
end
Settings(what, entries; alias=(;)) = Settings(what, entries, alias, Set{Symbol}())
_part(s::Settings, k) = getfield(s, k)
case_name(s::Settings, name) = get(_part(s, :alias), name, name)
case_name(entries, name) = name
given(s::Settings) = _part(s, :entries) # what the case gives, with `default`
given(entries) = entries
Base.keys(s::Settings) = keys(_part(s, :entries))
Base.haskey(s::Settings, name::Symbol) = haskey(_part(s, :entries), name)
Base.getproperty(s::Settings, name::Symbol) = s[name]
function Base.get(s::Settings, name::Symbol, missing_entry)
    entries, key = _part(s, :entries), case_name(s, name)
    push!(_part(s, :read), haskey(entries, key) ? key : :default)
    get(entries, key, get(entries, :default, missing_entry))
end
function Base.getindex(s::Settings, name::Symbol)
    e = get(s, name, nothing)
    isnothing(e) || return e
    throw(ArgumentError("give `$(_part(s, :what)).$(case_name(s, name))`, which the case reads, or `$(_part(s, :what)).default`"))
end

# an entry that nothing read has no effect: a misspelt name, or a field without an equation
function check_read(s::Settings, equations, others=())
    unread = setdiff(keys(s), _part(s, :read), (:default,), others)
    isempty(unread) || throw(ArgumentError("$(join(("`$(_part(s, :what)).$n`" for n ∈ unread), ", ")): nothing in this case reads it; " *
        (isempty(equations) ? "it solves no equation" : "its equations are those of $(join(equations, ", "))")))
end
check_read(s, equations, others=()) = nothing

# the entry the case gives under the name of the equation `name`, `nothing` where it takes that of `default`
own_entry(s::Settings, name) = get(_part(s, :entries), name, nothing)
own_entry(s, name) = nothing

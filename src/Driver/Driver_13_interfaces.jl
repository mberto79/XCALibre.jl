export Interface, Monolithic, Partitioned, InterfaceLog, InterfaceBalance

# NEW SECTION. Interfaces between regions, as a case gives them

"""
    Interface(:fluid => :heated_wall, :solid => :outer; law, map=Conformal(), rtol=1e-4, relax=1)
    Interface(:gas => :floor, :film; law=FilmSurface())

Couples a patch of one region to a patch of another by `law` (`ConjugateHeat()`, or an `AbstractInterfaceLaw` of your
own), which gives the condition of the fields it couples on both patches: the two configurations give none for them
there. `law=nothing` couples no field: conditions of the regions read the other side with `other_side(:T)`. The name of the
region of a film alone stands for the film's surface, `:film => :underside` for its side on the wall.

The faces are matched by `map`: `Conformal()` face to face, or [`Averaged`](@ref) where a side is the port of a component,
`:core => :inlet`. The values each side receives move the fraction `relax` of the way to their new ones in each pass. The
coupling loop stops, and a steady run is converged, once the imbalance of the coupled flux, `Σ|q₁ + q₂|A` over the larger of
`Σ|q₁|A` and `Σ|q₂|A`, is at most `rtol`.
"""
struct Interface{L,M}
    sides::NTuple{2,Pair{Symbol,Symbol}}
    law::L
    map::M
    rtol::Float64
    relax::Float64
end
function Interface(a::Union{Symbol,Pair{Symbol,Symbol}}, b::Union{Symbol,Pair{Symbol,Symbol}}; law, map=Conformal(), rtol=1e-4, relax=1)
    0 < relax <= 1 || throw(ArgumentError("Interface: `relax` is above 0 and at most 1, got $relax"))
    Interface((_place(a), _place(b)), law, map, Float64(rtol), Float64(relax))
end
_place(p::Pair) = p
_place(film::Symbol) = film => :surface
units(::Type{<:Interface}) = (;)

abstract type AbstractCoupling end

"""
    Partitioned(; passes=1)

A coupling of the regions of a simulation: in each stage of a time step (each iteration of a steady run) the regions
are solved in turn, each taking what the others last sent, at most `passes` times, fewer once the imbalance of every
interface is within its `rtol` and the residuals of the components within theirs.
"""
struct Partitioned <: AbstractCoupling
    passes::Int
    Partitioned(; passes::Integer=1) = new(_passes(passes))
end
_passes(n) = n >= 1 ? n : throw(ArgumentError("a coupling takes at least 1 pass, got $n"))

"""
    Monolithic(; passes=1, rtol=nothing, itmax=50, memory=15)

The default coupling of the regions of a simulation, implicit across their interfaces: each pass solves the regions in turn, as
[`Partitioned`](@ref) does, and then the equations of the fields the interfaces couple (the energy of each region) together, as
one linear system. The interface takes no iterations, whatever the resolution and the ratio of the conductivities, and the flux
that leaves one region is that which enters the other. A steady equation keeps its relaxation.

The system is solved by a flexible Krylov method preconditioned with the solves of the regions, each with its own solver settings and
the response of the regions before it at its interfaces, until the residual has fallen to `rtol` (by default the smallest of those of
the equations) or for `itmax` iterations; `memory` directions are kept, two vectors of the unknowns each. `passes > 1` repeats the
pass until the regions, solved in turn, change the fluxes by less than the `rtol` of the interface: what the properties and the flow
follow of the new temperatures. An interface with a law that has no implicit form (`implicit_exchange` of
[`AbstractInterfaceLaw`](@ref)), a port, `relax` below 1 or a region under an explicit integrator is exchanged between the solves.
"""
struct Monolithic <: AbstractCoupling
    passes::Int
    rtol::Union{Nothing,Float64}
    itmax::Int
    memory::Int
    Monolithic(; passes::Integer=1, rtol=nothing, itmax::Integer=50, memory::Integer=15) = new(_passes(passes), rtol, itmax, memory)
end

"""
    InterfaceLog

The log of an interface, `sim.log.<name>`: per iteration of the run, `step`, the coupling `iterations` taken and the
`imbalance` left; `rtol`, that of the interface.
"""
struct InterfaceLog
    step::Vector{Int}
    iterations::Vector{Int}
    imbalance::Vector{Float64}
    rtol::Float64
end
InterfaceLog(rtol) = InterfaceLog(Int[], Int[], Float64[], rtol)
converged(l::InterfaceLog) = !isempty(l.imbalance) && l.imbalance[end] <= l.rtol
checkpoint_state(l::InterfaceLog) = (; series=History(l.step), iterations=History(l.iterations), imbalance=History(l.imbalance))
restore_state!(l::InterfaceLog, s) = (restore_history!(l.step, s.series); restore_history!(l.iterations, s.iterations);
    restore_history!(l.imbalance, s.imbalance))

# an interface as the driver keeps it
mutable struct BoundInterface
    const name::Symbol
    const sides::Tuple{Any,Any} # an InterfaceSide or a Port each
    const law::Any
    const log::InterfaceLog
    passes::Int # of the coupling loop, the most of the stages of the step
    imbalance::Float64 # left after them, the largest of the stages
    fluxes::NamedTuple # name => the flux into each side at the last, summed over the patch
end
BoundInterface(name, sides, i::Interface) =
    (bind_interface!(sides..., i.map); BoundInterface(name, sides, i.law, InterfaceLog(i.rtol), 0, Inf, _no_flux(sides)))
Base.show(io::IO, i::BoundInterface) = print(io, "BoundInterface(:", i.name, ", ",
    join((repr(place(s)) for s ∈ i.sides), ", "), ")")
checkpoint_state(i::BoundInterface) = (; log=checkpoint_state(i.log), sides_state(i.sides)..., i.passes, i.imbalance, i.fluxes)
restore_state!(i::BoundInterface, s) = (restore_state!(i.log, s.log); restore_sides!(i.sides, s);
    (i.passes, i.imbalance, i.fluxes) = (s.passes, s.imbalance, s.fluxes); nothing)

# NEW SECTION. The coupling loop

# the components and then the regions in turn, each followed by what it sends, until the fluxes balance. First every side
# sends its state at the start of the stage, with the predicted fields
function couple!(sim::Simulation, stage)
    fresh = isempty(sim.components) ? () : [s for s ∈ _sides(sim) if s.fresh && faced(sim, s)]
    send_all!(sim)
    foreach(s -> s.fresh = true, fresh) # sent in full again once the components have given what their faces absorb
    for k ∈ 1:sim.coupling.passes
        foreach(c -> update!(c, sim), sim.components)
        for r ∈ sim.runs
            _launched(r) do
                iterate_region!(r.region, r.algorithm, outer_loops(sim.time), k)
                foreach(s -> s isa InterfaceSide && s.region === r.region.name && send!(s), _sides(sim))
            end
        end
        left = [balance!(i) for i ∈ sim.interfaces]
        balanced = all(((i, x),) -> x <= i.log.rtol, zip(sim.interfaces, left)) && all(c -> (k > 1 || isempty(c.patches)) && settled(c), sim.components) # patches are read before the regions solve
        foreach(j -> solve_jointly!(sim, j), sim.joint)
        if k == sim.coupling.passes || balanced
            foreach(i -> keep_worst!(i, stage, k, balance!(i)), sim.interfaces)
            break
        end
    end
end

# NEW SECTION. The equations the interfaces join

# the equations of the fields that interfaces with an implicit law couple, solved together
struct JointFields{S}
    runs::Vector{RegionRun}
    names::Vector{Symbol} # the unknown in each
    exchanges::Vector{Vector{ImplicitExchange}} # into the equation of each
    system::S
    rtol::Float64
    itmax::Int
end

joint_fields(::Partitioned, runs, interfaces) = JointFields[]
function joint_fields(c::Monolithic, runs, interfaces)
    sides = [(s, k) for i ∈ interfaces for k ∈ joined_fields(i, runs) for s ∈ i.sides] # and the index of the coupled field
    solved(s, k) = (s.region, s.names[k])
    places = unique(solved(s, k) for (s, k) ∈ sides)
    place(s, k) = findfirst(==(solved(s, k)), places)
    root = joined(length(places), [(place(s, k), place(s.other, k)) for (s, k) ∈ sides])
    [joint_fields(c, runs, [places[n] for n ∈ eachindex(places) if root[n] == r], sides) for r ∈ unique(root)]
end
function joint_fields((; rtol, itmax, memory)::Monolithic, runs, places, sides)
    runs = RegionRun[only(filter(r -> r.name === region, runs)) for (region, _) ∈ places]
    equations = [solved_equation(r, n) for (r, (_, n)) ∈ zip(runs, places)]
    exchanges = [ImplicitExchange[ImplicitExchange(s, k) for (s, k) ∈ sides if s.region === region && s.names[k] === n] for (region, n) ∈ places]
    into = [-find_term(Laplacian, e.eqn.model.terms).sign for e ∈ equations] # of a flux into the region, on the right-hand side
    add!(b, k, sign) = foreach(x -> add_exchange!(b, x, sign*into[k]), exchanges[k])
    _launched(first(runs)) do
        JointFields(runs, last.(places), exchanges, JointSystem(equations, add!; memory),
            Float64(something(rtol, minimum(e -> e.method.setup.rtol, equations))), itmax)
    end
end
# the coupled fields of an interface that can be solved together: the law has the exchange, each region a matrix
function joined_fields((; sides, law)::BoundInterface, runs)
    has_exchange(sides..., law) || return Int[]
    solves(s, k) = s.relax == 1 && _solves(solved_equation(only(filter(r -> r.name === s.region, runs)), s.names[k]))
    [k for k ∈ eachindex(first(sides).names) if all(s -> solves(s, k), sides)]
end
solved_equation(r, name) = (i = findfirst(e -> e isa Equation && e.unknown === r.region.fields[name], r.region.equations); isnothing(i) ? nothing : r.region.equations[i])
_solves(e) = _has_matrix(e) && e.unknown isa ScalarField && !isnothing(find_term(Laplacian, e.eqn.model.terms))

# the equations about the current values, until the quantities that follow their unknowns hold them; then what reads them
function solve_jointly!(sim, (; runs, names, exchanges, system, rtol, itmax)::JointFields)
    sides = [x.side for xs ∈ exchanges for x ∈ xs]
    _launched(first(runs)) do
        for _ ∈ 1:20
            foreach(r -> foreach(linearise!, (r.algorithm, r.algorithm.models...)), runs)
            residuals = assemble!(system)
            foreach(xs -> foreach(linearise!, xs), exchanges)
            solve!(system, residuals; rtol, itmax)
            holds = [solved!(m) for (r, n) ∈ zip(runs, names) for m ∈ r.algorithm.models if haskey(fields(m.params), n)]
            all(holds) && break
            send_all!(sim, sides)
        end
        foreach(_derive_from!, runs, names)
    end
    foreach(_ -> send_all!(sim, sides), 1:2) # the values, then the fluxes of them
end
# the derived fields of the model that owns the field `name`, then of the models that read it or another of its fields
function _derive_from!(r, name)
    (; models) = r.algorithm
    owners = filter(m -> haskey(fields(m.params), name), models) # none for a field of the flow
    names = (name, Iterators.flatten(keys(fields(m.params)) for m ∈ owners)...)
    foreach(derived!, owners)
    foreach(m -> any(∈(names), read_names(m.params)) && derived!(m), models)
end

# NEW SECTION. Values and balance

_sides(sim) = Iterators.flatten(i.sides for i ∈ sim.interfaces)
faced(sim, s) = any(c -> faces(c, s), sim.components)
# a relaxed value moves once in a pass, so what was last sent stays
send_all!(sim, sides=_sides(sim)) = foreach(s -> _on_side(send!, sim, s), (s for s ∈ sides if s isa InterfaceSide && (s.fresh || s.relax == 1)))
_on_side(f, sim, s::InterfaceSide) = _on_side(f, s, find_run(sim, s.region))
_on_side(f, sim, p::Port) = _on_side(f, p, find_run(sim, p.other.region))
_on_side(f, s, run::RegionRun) = _launched(() -> (all_current!(run.region); f(s)), run) # of the values its conditions read

# the imbalance of the fluxes the two sides last sent
function balance!(i::BoundInterface)
    balance = flux_balance(i.sides...)
    # coupled fields that name their flux alike add to one
    i.fluxes = foldl((sum, q) -> merge(sum, NamedTuple{(q.name,)}((sum[q.name] .+ q.into,))), balance; init=_no_flux(i.sides))
    maximum(q -> Float64(imbalance(i.law, q.sums)), balance; init=0.0)
end
_no_flux(sides) = NamedTuple(n => (0.0, 0.0) for n ∈ unique(flux_name(c.condition.law, c.condition.side) for c ∈ patch_side(sides).coupled if has_flux(c)))
function keep_worst!(i::BoundInterface, stage, passes, left)
    first = stage == 1
    i.passes, i.imbalance = first ? passes : max(i.passes, passes), first ? left : max(i.imbalance, left)
end

record!(i::BoundInterface, step) =
    (push!(i.log.step, step); push!(i.log.iterations, i.passes); push!(i.log.imbalance, i.imbalance); isfinite(i.imbalance))

# NEW SECTION. Monitor

"""
    InterfaceBalance(interface; every=Iterations(1), start=nothing, stop=nothing, name=nothing, format=CSV())

Monitor of the balance of an interface of the simulation: each coupled flux into its two sides (`Q_<region>`, the heat flow
of `ConjugateHeat()`; `Q_<component>` at a port), their `imbalance` as `rtol` tests it and the coupling `iterations` taken. Series
`postProcessing/<interface>/balance.csv`.
"""
struct InterfaceBalance <: AbstractMonitor
    interface::Symbol
end
spans_regions(::InterfaceBalance) = true
monitor_name(m::InterfaceBalance) = String(m.interface)
series_file(m::InterfaceBalance, r::Recorded, folder) = joinpath("postProcessing", String(m.interface), something(r.name, "balance") * _extension(r.format))
function _interface_of((; region, params)::Bound{InterfaceBalance})
    i = findfirst(x -> x.name === params.interface, region.interfaces)
    isnothing(i) && throw(ArgumentError("InterfaceBalance: no interface $(params.interface); the interfaces are " *
        join((x.name for x ∈ region.interfaces), ", ")))
    region.interfaces[i]
end
define!(m::Bound{InterfaceBalance}) = (_interface_of(m); m)
measure(m::Bound{InterfaceBalance}) = (i = _interface_of(m); (; (Symbol(n, :_, first(place(s))) => q for (n, qs) ∈ pairs(i.fluxes) for (s, q) ∈ zip(i.sides, qs))...,
    i.imbalance, iterations=i.passes))
checkpoint_state(::Bound{InterfaceBalance}) = nothing # that of the interface

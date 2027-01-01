export Interface, Partitioned, InterfaceLog, InterfaceBalance

# NEW SECTION. Interfaces between regions, as a case gives them

"""
    Interface(:fluid => :heated_wall, :solid => :outer; law, map=Conformal(), rtol=1e-4, relax=1)

Couples a patch of one region to a patch of another by `law` (`ConjugateHeat()`, or an `AbstractInterfaceLaw` of your
own), which gives the condition of the fields it couples on both patches: the two configurations give none for them
there. `law=nothing` couples no field: conditions of the regions read the other side with `other_side(:T)`. The faces
are matched by `map`: `Conformal()` face to face, or [`Averaged`](@ref) where a side is the port of a component,
`:core => :inlet`. The values each side receives move the fraction `relax` of the way to their new ones in each pass. The coupling loop stops, and a steady run is converged, once the imbalance of the coupled flux,
`Σ|q₁ + q₂|A` over the larger of `Σ|q₁|A` and `Σ|q₂|A`, is at most `rtol`.
"""
struct Interface{L,M}
    sides::NTuple{2,Pair{Symbol,Symbol}}
    law::L
    map::M
    rtol::Float64
    relax::Float64
end
function Interface(a::Pair{Symbol,Symbol}, b::Pair{Symbol,Symbol}; law, map=Conformal(), rtol=1e-4, relax=1)
    0 < relax <= 1 || throw(ArgumentError("Interface: `relax` is above 0 and at most 1, got $relax"))
    Interface((a, b), law, map, Float64(rtol), Float64(relax))
end
units(::Type{<:Interface}) = (;)

"""
    Partitioned(; iterations=1)

The coupling of the regions of a simulation: in each stage of a time step (each iteration of a steady run) the regions
are solved in turn, each taking what the others last sent, at most `iterations` times, fewer once the imbalance of every
interface is within its `rtol` and the residuals of the components within theirs.
"""
struct Partitioned
    iterations::Int
    Partitioned(; iterations::Integer=1) = iterations >= 1 ? new(iterations) :
        throw(ArgumentError("Partitioned takes iterations of at least 1, got $iterations"))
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
    for k ∈ 1:sim.coupling.iterations
        sim.clock.passes = k*sim.outer_loops
        foreach(c -> update!(c, sim), sim.components)
        for r ∈ sim.runs
            _launched(r) do
                iterate_region!(r.region, r.algorithm, sim.outer_loops, (k - 1)*sim.outer_loops)
                foreach(s -> s isa InterfaceSide && s.region === r.region.name && send!(s), _sides(sim))
            end
        end
        left = [balance!(i) for i ∈ sim.interfaces]
        balanced = all(((i, x),) -> x <= i.log.rtol, zip(sim.interfaces, left)) && all(c -> (k > 1 || isempty(c.patches)) && settled(c), sim.components) # patches are read before the regions solve
        if k == sim.coupling.iterations || balanced
            foreach((i, x) -> keep_worst!(i, stage, k, x), sim.interfaces, left)
            break
        end
    end
end
_sides(sim) = Iterators.flatten(i.sides for i ∈ sim.interfaces)
faced(sim, s) = any(c -> faces(c, s), sim.components)
# a relaxed value moves once in a pass, so what was last sent stays
send_all!(sim, sides=_sides(sim)) = foreach(s -> _on_side(send!, sim, s), (s for s ∈ sides if s isa InterfaceSide && (s.fresh || s.relax == 1)))
_on_side(f, sim, s::InterfaceSide) = _launched(() -> f(s), find_run(sim, s.region))
_on_side(f, sim, p::Port) = _launched(() -> f(p), find_run(sim, p.other.region))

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
struct InterfaceBalance{E,S,B,N,O,I} <: AbstractMonitor
    interface::Symbol
    every::E
    start::S
    stop::B
    name::N
    format::O
    bound::I
end
InterfaceBalance(interface::Symbol; every=Iterations(1), start=nothing, stop=nothing, name=nothing, format=CSV()) =
    InterfaceBalance(interface, every, start, stop, name, format, nothing)
spans_regions(::InterfaceBalance) = true
monitor_name(m::InterfaceBalance) = String(something(m.name, m.interface))
series_file(m::InterfaceBalance, folder="") = joinpath("postProcessing", String(m.interface), "$(something(m.name, "balance"))$(_extension(m.format))")
function setup(m::InterfaceBalance, sim)
    i = findfirst(x -> x.name === m.interface, sim.interfaces)
    isnothing(i) && throw(ArgumentError("InterfaceBalance: no interface $(m.interface); the interfaces are " *
        join((x.name for x ∈ sim.interfaces), ", ")))
    InterfaceBalance(m.interface, m.every, m.start, m.stop, m.name, m.format, sim.interfaces[i])
end
update!(::InterfaceBalance, sim) = nothing
row(m::InterfaceBalance, sim) = (; (Symbol(n, :_, first(place(s))) => q for (n, qs) ∈ pairs(m.bound.fluxes) for (s, q) ∈ zip(m.bound.sides, qs))...,
    m.bound.imbalance, iterations=m.bound.passes)

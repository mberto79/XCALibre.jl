export Averaged

# NEW SECTION: the region of a component

# the domain of a component: no cells, on the ranks of a mesh
struct NoCells{M<:AbstractMesh} <: AbstractDomain
    ranks::M
end
value_type(d::NoCells) = value_type(d.ranks)
allreduce(d::NoCells, op, x) = allreduce(d.ranks, op, x)
rank_broadcast(d::NoCells, x, root) = rank_broadcast(d.ranks, x, root)
allgather(d::NoCells, xs) = allgather(d.ranks, xs)
is_report_rank(d::NoCells) = is_report_rank(d.ranks)

# a patch a component faces itself, with the face data the component owns there
mutable struct FacedPatch <: RegionPatch
    const region::Symbol
    const patch::Symbol
    const position::Int
    const faces::UnitRange{Int}
    const fields::NamedTuple
    const data::Dict{Symbol,AbstractVector}
    bound::Any
    FacedPatch(region, patch, mesh, fields) = new(region, patch, something(boundary_index(mesh.boundaries, patch), 0),
        patch_ids(mesh, patch), fields, Dict{Symbol,AbstractVector}(), nothing)
end
Base.show(io::IO, s::FacedPatch) = print(io, "FacedPatch(:", s.region, " => :", s.patch, ")")
place(s::FacedPatch) = s.region => s.patch

function patch_values!(sides, ::OnPatch{name,optional}, bc, label) where {name,optional}
    i = findfirst(s -> s isa FacedPatch && s.position == patch_index(bc) && haskey(s.data, name), sides)
    isnothing(i) && optional && return nothing
    isnothing(i) && throw(ArgumentError("$label reads on_patch(:$name), which no component of the simulation gives on its patch"))
    sides[i].data[name]
end

# NEW SECTION: a patch against a port

"""
    Averaged(; weight=Area())

The map of an interface between a patch and a port of a component: the port reads the averages over the patch, weighted
by [`Area`](@ref) or [`MassFlux`](@ref) (by the area where no net mass crosses), and its fluxes summed; what the component
sets, a number or a function of the position `x -> ...`, applies to every face.
"""
struct Averaged{W}
    weight::W
end
Averaged(; weight=Area()) = Averaged(weight)

"""
    Port

A port of a component, as its `update!` has it: `port.T0` reads what the patch of the interface has, an average or a flux
(positive from the first side of the interface to the second), and `set!(port; T0=900.0)` gives what it shall have. The law
of the interface has the names.
"""
mutable struct Port
    const interface::Symbol
    const index::Int # 1 or 2, in the order of the interface
    const component::Symbol
    const name::Symbol
    const law::Any
    const map::Any
    values::NamedTuple # what the patch has, as the component reads it
    given::NamedTuple # name => what the component set: a number, a function of the position, or nothing
    start::NamedTuple # the averages of the initial fields, for what it has not set
    taken::NamedTuple # the fluxes among the values when it last updated
    crossing::NamedTuple # flux => (through the patch now, below which it does not count)
    fresh::Bool # nothing sent yet: what is set first is taken as it is
    other::Any # the InterfaceSide
    Port(interface, index, component, name, law, map) =
        new(interface, index, component, name, law, map, (;), (;), (;), (;), (;), true, nothing)
end
Base.show(io::IO, p::Port) = (g(s) = getfield(p, s); print(io, "Port(", g(:interface), ", :", g(:component), " => :", g(:name), ", ", g(:values), ")"))
place(p::Port) = p.component => p.name
side_type(p::Port, k) = PortSide{p.index,p.other.names[k]}()

Base.hasproperty(p::Port, s::Symbol) = haskey(getfield(p, :values), s) || s ∈ fieldnames(Port)
Base.propertynames(p::Port) = keys(getfield(p, :values))
function Base.getproperty(p::Port, s::Symbol)
    values = getfield(p, :values)
    haskey(values, s) && return values[s]
    s ∈ fieldnames(Port) || throw(ArgumentError("the port $(getfield(p, :name)) has no value $s; it has $(join(keys(values), ", "))"))
    getfield(p, s)
end

port_value(x) = x # a number, or a function of the position
port_value(x::ModelFramework.NamedValue) = x[]

"""
    set!(port; names...)

Gives the patch of the interface of `port` the named values, each a number or a function of the position; what is not set
again stays. A checkpoint keeps the numbers; a function is set again by `start!` or `update!`.
"""
function set!(p::Port; names...)
    unknown = setdiff(keys(names), keys(p.given))
    isempty(unknown) || throw(ArgumentError("the port $(getfield(p, :name)) takes $(join(keys(p.given), ", ")), not $(join(unknown, ", "))"))
    p.given = merge(p.given, map(port_value, NamedTuple(names)))
    p
end

function bind_interface!(a::InterfaceSide, p::Port, how)
    s, zeros = a, names -> NamedTuple{names}(map(_ -> 0.0, names))
    append!(s.coupled, (CoupledField(condition_of(s, n), mesh(s.bound)) for n ∈ s.names))
    k = eachindex(s.names)
    laws = [c.condition.law for c ∈ s.coupled]
    fluxes = Tuple(flux_name(laws[i], side_type(s, i)) for i ∈ k if has_flux(s.coupled[i]))
    p.values = zeros(_union(sends(laws[i], side_type(s, i)) for i ∈ k))
    clash = intersect(fluxes, keys(p.values))
    isempty(clash) && allunique(fluxes) || throw(ArgumentError("$(nameof(typeof(s.law))): at a port each value and flux needs a name of its own"))
    p.values = merge(p.values, zeros(fluxes))
    given = _union(sends(laws[i], side_type(p, i)) for i ∈ k)
    p.given, p.start = NamedTuple{given}(map(_ -> nothing, given)), zeros(given)
    p.taken, p.crossing = zeros(fluxes), NamedTuple{fluxes}(map(_ -> (0.0, 0.0), fluxes))
    check_given(a)
end
bind_interface!(p::Port, a::InterfaceSide, how) = bind_interface!(a, p, how)
# the side of an interface that is a patch, the first of two
patch_side(sides) = first(s for s ∈ sides if s isa InterfaceSide)
_union(names) = Tuple(unique(Iterators.flatten(names)))

# the averages and fluxes of the patch, one reduction for all its fields
function _send!(s::InterfaceSide, p::Port, on_patch, relax)
    r, weight = s.bound, _weights(getfield(p, :map).weight, s.bound)
    sums = mapreduce(c -> (side_values!(c, mesh(r), r.clock.time); collect(Float64, station_sums(c, s.faces, mesh(r).faces.area, weight))), vcat, s.coupled)
    sums = allreduce(r, +, sums)
    now, crossing, i, σ = p.values, p.crossing, 0, s.index == 1 ? -1 : 1
    for c ∈ s.coupled
        n = length(c.out)
        (w, w_abs, A), (by_weight, by_area) = view(sums, i+1:i+3), (view(sums, i+3+j*n+1:i+3+(j+1)*n) for j ∈ 0:1)
        averages = average(r, (w, w_abs, A), by_weight, by_area)
        now = merge(now, NamedTuple{keys(c.out)}(Tuple(averages)))
        if has_flux(c)
            name = flux_name(c.condition.law, c.condition.side)
            through = σ*sums[i+3+2n+1]
            now, crossing = merge(now, NamedTuple{(name,)}((through,))), merge(crossing, NamedTuple{(name,)}(((through, sums[i+3+2n+2]),)))
        end
        i += 5 + 2n
    end
    p.values = relax == 1 ? now : map((x₀, x) -> x₀ + relax*(x - x₀), p.values, now)
    p.crossing = crossing
    nothing
end
# Σwx/Σw, by area where the weights cancel (a mass flux that enters and leaves)
average(r, (w, w_abs, area), by_weight, by_area) = abs(w) > sqrt(eps(value_type(mesh(r))))*w_abs ? by_weight./w : by_area./area
# over the patch: Σw, Σ|w|, ΣA, Σw x and ΣA x of each value x sent, ΣqA and Σq_ref A
function station_sums((; out, flux, scale)::CoupledField, faces, area, weight)
    xs, i0 = values(out), first(faces) - 1
    patch_sum(faces, area) do f
        i, w, A = f - i0, weight[f], area[f]
        x = map(a -> a[i], xs)
        SVector((w, abs(w), A, map(x -> w*x, x)..., map(x -> A*x, x)..., flux[i]*A, scale[i]*A))
    end
end

# what the patch reads starts as the averages of the initial fields; a port reads its patch once the region has started
send_initial!(s::InterfaceSide, ::Port) = nothing
function send_initial!(p::Port)
    s = p.other
    p.fresh = true
    (; faces, boundary_cellsID) = mesh(s.bound)
    A = faces.area
    integral(x) = allreduce_sum(s.bound, patch_sum(f -> A[f]*x(f), s.faces, A))
    area = integral(one)
    p.start = NamedTuple{keys(p.start)}(map(keys(p.start)) do n
        φ = get(s.fields, starts_from(s.law, n), nothing)
        φ isa AbstractScalarField ? Float64(integral(f -> φ[boundary_cellsID[f]])/area) : 0.0
    end)
    each_given((x, n) -> spread!(x, something(p.given[n], p.start[n]), s, 1.0), p)
end

# to every face what the component set, relaxed; before it, what the patch has or started from
function send!(p::Port)
    s = p.other
    for (k, c) ∈ pairs(s.coupled), n ∈ needs(c.condition.law, side_type(p, k))
        isnothing(p.given[n]) && throw(ArgumentError("the component $(p.component) gives no `$n` at its port $(getfield(p, :name)): " *
            "call `set!(component.$(getfield(p, :name)); $n=...)` in its update!"))
    end
    each_given((x, n) -> spread!(x, something(p.given[n], get(p.values, n, p.start[n])), s, p.fresh ? 1.0 : s.relax), p)
    p.fresh = false
    nothing
end
# `f(faces, name)` of each value the conditions of the patch read
each_given(f, p::Port) = for c ∈ p.other.coupled, (n, x) ∈ pairs(patch_data(c.condition).other)
    f(x, n)
end
_received(p::Port) = ()
# what a component set before a restart on another number of ranks, where the values its patch received are not kept
resume!(::InterfaceSide) = nothing
resume!(p::Port) = p.fresh && each_given((x, n) -> isnothing(p.given[n]) || spread!(x, p.given[n], p.other, 1.0), p)
spread!(x, v, s, relax) = isempty(x) || relaxed!(() -> _spread!(x, v, s), (x,), relax)
_spread!(x, v::Number, s) = fill!(x, v)
_spread!(x, v, s) = copyto!(x, eltype(x).(v.(Array(PatchView(mesh(s.bound), s.faces).centres))))

# a component has updated from what its port reads
took!(p::Port) = (p.taken = NamedTuple{keys(p.taken)}(p.values); nothing)

# a number for what a component set: the average over the patch of a function, weighted as those the port reads
given_number(p::Port, ::Nothing) = nothing
given_number(p::Port, v::Number) = Float64(v)
function given_number(p::Port, v)
    s = p.other
    r, x, i0 = s.bound, face_array(PatchView(mesh(s.bound), s.faces)), first(s.faces) - 1
    _spread!(x, v, s)
    weight, A = _weights(getfield(p, :map).weight, r), mesh(r).faces.area
    w, w_abs, area, by_weight, by_area = allreduce_sum(r, patch_sum(s.faces, A) do f
        SVector(weight[f], abs(weight[f]), A[f], weight[f]*x[f-i0], A[f]*x[f-i0])
    end)
    Float64(average(r, (w, w_abs, area), by_weight, by_area))
end

flux_balance(a::Port, b::InterfaceSide) = map(q -> (; q..., into=reverse(q.into)), flux_balance(b, a))
function flux_balance(s::InterfaceSide, p::Port)
    given, σ = map(v -> given_number(p, v), p.given), s.index == 1 ? -1 : 1
    map(filter(k -> has_flux(s.coupled[k]), eachindex(s.names))) do k
        (; law, side) = s.coupled[k].condition
        name = flux_name(law, side)
        q, scale = p.crossing[name]
        q_port = port_flux(law, side_type(p, k), given, p.taken)
        (; name, into=(σ*q, -σ*q_port), sums=(abs(q - q_port), abs(q), abs(q_port), scale))
    end
end

checkpoint_state(p::Port) = (; p.values, given=map(v -> something(given_number(p, v), NaN), p.given), p.start, p.taken, p.crossing)
function restore_state!(p::Port, s::NamedTuple)
    p.values, p.start, p.taken, p.crossing = s.values, s.start, s.taken, s.crossing
    # a function is not kept: the one set now stays
    p.given = map((now, v) -> now isa Union{Nothing,Number} ? (isnan(v) ? nothing : v) : now, p.given, s.given)
    nothing
end

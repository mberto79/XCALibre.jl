export FieldAverage

# NEW SECTION. Accumulators: running means of the samples taken in their window, weighted by time

# a monitor that averages samples: FieldAverage, FieldRMS, ReynoldsStress. It declares its running means, which `roles`
# names in the order of its `fields`
abstract type AbstractAccumulator <: AbstractMonitor end

accumulates(::Type{<:AbstractAccumulator}) = true

# a new simulation starts a new average; its arrays are carried from step to step
function setup(m::AbstractAccumulator, state)
    own = state[keys(fields(m))]
    foreach(n -> restart_data!(state.region, n, own[n]), keys(own))
    (; NamedTuple{roles(m)}(values(own))..., source=_source(m, state.region), weight=NamedValue(0.0))
end

# each sample weighs the step it closes (one per iteration of a steady run); W accumulates on the host in Float64
function update!(m::Bound{<:AbstractAccumulator})
    w = Float64(m.region.clock.dt)
    w > 0 || return nothing # a clock without a step (dt 0) would divide 0 by 0
    W = set!(m.weight, m.weight[] + w)[]
    _accumulate!(m, eltype(first(parts(m.mean)).values)(w/W))
    nothing
end

# the cell field a monitor names
_source(m, region) = Driver.cell_field(m, m.field, _region_field(region, m.field))
_vector(m, φ) = φ isa VectorField ? φ :
    throw(ArgumentError("$(nameof(typeof(m))) reads a vector field; $(m.field) is a $(nameof(typeof(φ)))"))

# the field a monitor writes: its name, or the field's name and the suffix of its kind
_default_name(name, field, suffix) = String(name)
_default_name(::Nothing, field::Symbol, suffix) = string(field, suffix)
# the field a monitor reads, by name
_by_name(M, field::Symbol) = field
_by_name(M, field) = throw(Removed08("$M(field object)", "give the field by name, `$M(:U)`"))

# NEW SECTION. Field average

struct FieldAverage <: AbstractAccumulator
    field::Symbol
    name::String
end

"""
    FieldAverage(field::Symbol; name="<field>_mean", start=nothing, stop=nothing, every=Iterations(1))

Time average of the field `field` (e.g. `:U`), each time step weighted by its length (each iteration by one in
steady runs), over the window `start` to `stop` (`AtIteration(n)`, `AtTime(t)` or `nothing`). It is written with
the results as the field `name`; `every` sets when it is updated outside the results, and has no effect on
the average, which takes every step of its window. Given to `Simulation(model, config; monitors=...)`.
"""
FieldAverage(field::Union{Symbol,AbstractField}; name=nothing, schedule...) =
    Recorded(FieldAverage(_by_name(:FieldAverage, field), _default_name(name, field, "_mean")); schedule...)

fields(m::FieldAverage) = NamedTuple{(Symbol(m.name),)}((FieldSpec(Like{m.field}),))
roles(::FieldAverage) = (:mean,)
_accumulate!(avg::Bound{FieldAverage}, α) =
    foreach((m, x) -> (@. m.values += α*(x.values - m.values)), parts(avg.mean), parts(avg.source))

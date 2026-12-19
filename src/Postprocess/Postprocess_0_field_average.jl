export FieldAverage

# NEW SECTION. Accumulators: running means of the samples taken in their window, weighted by time

# a monitor that averages samples: FieldAverage, FieldRMS, ReynoldsStress; the constructor records the field's name
# and the window, the simulation allocates what it declares and setup binds (fields `nothing` until then)
abstract type AbstractAccumulator <: AbstractMonitor end

accumulates(::Type{<:AbstractAccumulator}) = true

# a new simulation starts a new average; its arrays are carried from step to step
function setup(m::AbstractAccumulator, region)
    φ = _monitor_field(region, m)
    b = _bound(m, φ, region)
    foreach(((n, f),) -> restart_data!(region, n, f), accumulated_fields(b))
    b
end
checkpoint_state(m::AbstractAccumulator) = (weight=m.weight[],)
restore_state!(m::AbstractAccumulator, data) = (m.weight[] = data.weight; nothing)

# each sample weighs the step it closes (one per iteration of a steady run); W accumulates on the host in Float64
function update!(m::AbstractAccumulator, region)
    w = Float64(region.clock.dt)
    w > 0 || return nothing # a clock without a step (dt 0) would divide 0 by 0
    W = m.weight[] += w
    _accumulate!(m, eltype(first(_components(m.mean)).values)(w/W))
    nothing
end

# the cell field a monitor names; the field-object form reaches setup only outside run!(model, config)
_monitor_field(region, m) = Driver.cell_field(m, _source(m), _region_field(region, _source(m)))
_vector_field(m, φ) = φ isa VectorField ? φ :
    throw(ArgumentError("$(nameof(typeof(m))) reads a vector field; $(m.field) is a $(nameof(typeof(φ)))"))

_components(f::ScalarField) = (f,)
_components(f::VectorField) = (f.x, f.y, f.z)
# the field a monitor writes: its name, or the field's name and the suffix of its kind
_default_name(name, field, suffix) = String(name)
_default_name(::Nothing, field::Symbol, suffix) = string(field, suffix)
_default_name(::Nothing, field, suffix) = throw(ArgumentError("give the field by name, e.g. :U"))
# the name of the field a monitor reads, which its declared fields take the type of
_source(m) = m.field isa Symbol ? m.field : throw(ArgumentError("$(nameof(typeof(m))): give the field by name, e.g. :U"))

# NEW SECTION. Field average

struct FieldAverage{F,T,S,N} <: AbstractAccumulator
    field::F
    name::String
    mean::T
    start
    stop
    every
    weight::N
    source::S
end

"""
    FieldAverage(field::Symbol; name="<field>_mean", start=nothing, stop=nothing, every=Iterations(1))

Time average of the field `field` (e.g. `:U`), each time step weighted by its length (each iteration by one in
steady runs), over the window `start` to `stop` (`AtIteration(n)`, `AtTime(t)` or `nothing`). It is written with
the results as the field `name`; `every` sets when it is updated outside the results, and has no effect on
the average, which takes every step of its window. Given to `Simulation(model, config; monitors=...)`.
"""
FieldAverage(field; name=nothing, start=nothing, stop=nothing, every=nothing, update_interval=nothing) =
    FieldAverage(field, _default_name(name, field, "_mean"), nothing, start, stop, something(every, update_interval, Some(nothing)),
        nothing, nothing)

fields(m::FieldAverage) = NamedTuple{(Symbol(m.name),)}((FieldSpec(Like{_source(m)}),))
_bound(m::FieldAverage, φ, region) = FieldAverage(m.field, m.name, shared_field(region, Symbol(m.name)), m.start, m.stop, m.every, Ref(0.0), φ)

_accumulate!(avg::FieldAverage, α) =
    foreach((m, x) -> (@. m.values += α*(x.values - m.values)), _components(avg.mean), _components(avg.source))

outputs(avg::FieldAverage) = (avg.name => avg.mean,)
accumulated_fields(avg::FieldAverage) = (Symbol(avg.name) => avg.mean,)

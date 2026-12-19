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
function _monitor_field(region, m)
    m.field isa Symbol || throw(ArgumentError("$(nameof(typeof(m))): give the field by name, e.g. :U"))
    _region_field(region, m.field)
end
_vector_field(m, φ) = φ isa VectorField ? φ :
    throw(ArgumentError("$(nameof(typeof(m))) reads a vector field; $(m.field) is a $(nameof(typeof(φ)))"))

_components(f::ScalarField) = (f,)
_components(f::VectorField) = (f.x, f.y, f.z)
# the name of the averaged field, which a declared field takes the type of
_source(m) = m.field isa Symbol ? m.field : throw(ArgumentError("$(nameof(typeof(m))): give the field by name, e.g. :U"))
_own(region, n) = Simulate.shared_field(region, n)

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
    FieldAverage(
    #required arguments
    field;
    name::String,

    #optional keyword arguments
    start::Union{Real,AtIteration,AtTime,Nothing},
    stop::Union{Real,AtIteration,AtTime,Nothing},
    update_interval::Union{Real,Iterations,TimeInterval,Nothing})

Time average of a field, each time step weighted by its length (each iteration by one in steady runs). Once created, should be passed to the `Configuration` object as an argument with keyword `postprocess`; the simulation allocates the average when it is built.

# Input arguments 
- `field` the `VectorField` or `ScalarField` to be averaged, e.g , `model.momentum.U`, or its name, e.g. `:U`.
- `name::String` the name of the field to be averaged, e.g "U_mean", this is used only when exporting to .vtk format

# Optional arguments
- `start::Union{Real,AtIteration,AtTime,Nothing}` optional keyword which specifies the start time/iteration of the averaging window, for **steady** simulations, this is in **iterations**, for **transient** simulations it is in **flow time**.   
- `stop::Union{Real,AtIteration,AtTime,Nothing}` optional keyword which specifies the end iteration/time of the averaging window. Default value is the last iteration/timestep. 
- `update_interval::Union{Real,Iterations,TimeInterval,Nothing}` has no effect on the result: the average takes every time step (iteration) of its window, each weighted by its time step (by one in steady runs). The frequency of writing the post-processed fields is specified by the `write_interval` in `Configuration`.
"""
FieldAverage(field; name::AbstractString, start::Union{Real,AtIteration,AtTime,Nothing}=nothing, stop::Union{Real,AtIteration,AtTime,Nothing}=nothing,
    update_interval::Union{Real,Iterations,TimeInterval,Nothing}=nothing) = FieldAverage(field, String(name), nothing, start, stop, update_interval, nothing, nothing)

fields(m::FieldAverage) = NamedTuple{(Symbol(m.name),)}((FieldSpec(Like{_source(m)}),))
_bound(m::FieldAverage, φ, region) = FieldAverage(m.field, m.name, _own(region, Symbol(m.name)), m.start, m.stop, m.every, Ref(0.0), φ)

_accumulate!(avg::FieldAverage, α) =
    foreach((m, x) -> (@. m.values += α*(x.values - m.values)), _components(avg.mean), _components(avg.source))

outputs(avg::FieldAverage) = (avg.name => avg.mean,)
accumulated_fields(avg::FieldAverage) = (Symbol(avg.name) => avg.mean,)

export FieldAverage

# NEW SECTION. Accumulators: running means of the samples taken in their window, with weights 1/n

# a monitor that averages samples: FieldAverage, FieldRMS, ReynoldsStress; the constructor records the field's name
# and the window, setup allocates (fields `nothing` until then)
abstract type AbstractAccumulator <: AbstractMonitor end

# a new simulation starts a new average; its arrays are carried from step to step
function setup(m::AbstractAccumulator, region)
    φ = _monitor_field(region, m)
    b = _bound(m, φ)
    foreach(((n, f),) -> restart_data!(region, n, f), accumulated_fields(b))
    b
end
checkpoint_state(m::AbstractAccumulator) = (samples=m.samples[],)
restore_state!(m::AbstractAccumulator, data) = (m.samples[] = data.samples; nothing)
_next_sample!(m::AbstractAccumulator) = (m.samples[] += 1)

# the cell field a monitor names; the field-object form reaches setup only outside run!(model, config)
function _monitor_field(region, m)
    m.field isa Symbol || throw(ArgumentError("$(nameof(typeof(m))): give the field by name, e.g. :U"))
    _region_field(region, m.field)
end
_vector_field(m, φ) = φ isa VectorField ? φ :
    throw(ArgumentError("$(nameof(typeof(m))) reads a vector field; $(m.field) is a $(nameof(typeof(φ)))"))

_components(f::ScalarField) = (f,)
_components(f::VectorField) = (f.x, f.y, f.z)
_like(f::ScalarField) = ScalarField(f.mesh)
_like(f::VectorField) = VectorField(f.mesh)
_like(f) = throw(ArgumentError("Unsupported field type: $(typeof(f))"))

function _update_running_mean!(stored_field_vals, current_vals, n)
    a = 1.0 / n
    b = 1.0 - a
    @. stored_field_vals = b * stored_field_vals + a * current_vals
    return nothing
end

# NEW SECTION. Field average

struct FieldAverage{F,T,S,N} <: AbstractAccumulator
    field::F
    name::String
    mean::T
    start
    stop
    every
    samples::N
    source::S
end

"""
    FieldAverage(
    #required arguments
    field;
    name::String,

    #optional keyword arguments
    start::Union{Real,Nothing},
    stop::Union{Real,Nothing},
    update_interval::Union{Real,Nothing})

Time average of a field. Once created, should be passed to the `Configuration` object as an argument with keyword `postprocess`; the simulation allocates the average when it is built.

# Input arguments 
- `field` the `VectorField` or `ScalarField` to be averaged, e.g , `model.momentum.U`, or its name, e.g. `:U`.
- `name::String` the name of the field to be averaged, e.g "U_mean", this is used only when exporting to .vtk format

# Optional arguments
- `start::Union{Real,Nothing}` optional keyword which specifies the start time/iteration of the averaging window, for **steady** simulations, this is in **iterations**, for **transient** simulations it is in **flow time**.   
- `stop::Union{Real,Nothing}` optional keyword which specifies the end iteration/time of the averaging window. Default value is the last iteration/timestep. 
- `update_interval::Union{Real,Nothing}` optional keyword which specifies how often the time average of the field is updated and stored (default value is 1 i.e average updates every timestep/iteration). Note that the frequency of writing the post-processed fields is specified by the `write_interval` in `Configuration`. 
"""
FieldAverage(field; name::AbstractString, start::Union{Real,Nothing}=nothing, stop::Union{Real,Nothing}=nothing,
    update_interval::Union{Real,Nothing}=nothing) = FieldAverage(field, String(name), nothing, start, stop, update_interval, nothing, nothing)

_bound(m::FieldAverage, φ) = FieldAverage(m.field, m.name, _like(φ), m.start, m.stop, m.every, Ref(0), φ)

function update!(avg::FieldAverage, region)
    n = _next_sample!(avg)
    foreach((m, f) -> _update_running_mean!(m.values, f.values, n), _components(avg.mean), _components(avg.source))
end

outputs(avg::FieldAverage) = (avg.name => avg.mean,)
accumulated_fields(avg::FieldAverage) = (Symbol(avg.name) => avg.mean,)

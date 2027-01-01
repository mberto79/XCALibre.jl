export FieldRMS

struct FieldRMS{F,T,S,N} <: AbstractAccumulator
    field::F
    name::String
    mean::T
    var::T
    rms::T
    start
    stop
    every
    weight::N
    source::S
end

"""
    FieldRMS(
    #required arguments
    field;
    name::String,

    #optional keyword arguments
    start::Union{Real,AtIteration,AtTime,Nothing},
    stop::Union{Real,AtIteration,AtTime,Nothing},
    update_interval::Union{Real,Iterations,TimeInterval,Nothing})
Root mean square of the fluctuations of a field over the averaging window, each time step weighted by its length (each iteration by one in steady runs). Once created, should be passed to the `Configuration` object as an argument with keyword `postprocess`; the simulation allocates its fields when it is built.

# Input arguments 
- `field` the `VectorField` or `ScalarField`, e.g , `model.momentum.U`, or its name, e.g. `:U`.
- `name::String` the name/label of the field, e.g "U_rms", this is used only when exporting to .vtk format


# Optional arguments
- `start::Union{Real,AtIteration,AtTime,Nothing}` optional keyword which specifies the start of the RMS calculation window, for **steady** simulations, this is in **iterations**, for **transient** simulations it is in **flow time**.   
- `stop::Union{Real,AtIteration,AtTime,Nothing}` optional keyword which specifies the end iteration/time of the RMS calculation window. Default value is the last iteration/timestep. 
- `update_interval::Union{Real,Iterations,TimeInterval,Nothing}` has no effect on the result: the RMS takes every time step (iteration) of its window. The frequency of writing the post-processed fields is specified by the `write_interval` in `Configuration`.
"""
FieldRMS(field; name::AbstractString, start::Union{Real,AtIteration,AtTime,Nothing}=nothing, stop::Union{Real,AtIteration,AtTime,Nothing}=nothing,
    update_interval::Union{Real,Iterations,TimeInterval,Nothing}=nothing) =
    FieldRMS(field, String(name), nothing, nothing, nothing, start, stop, update_interval, nothing, nothing)

fields(m::FieldRMS) = (s = _source(m); NamedTuple{(Symbol(m.name), Symbol(m.name, :_var), Symbol(m.name, :_mean))}(
    (FieldSpec(Like{s}), FieldSpec(Like{s}; output=false), FieldSpec(Like{s}; output=false))))
_bound(m::FieldRMS, φ, region) = FieldRMS(m.field, m.name, (shared_field(region, Symbol(m.name, x)) for x ∈ (:_mean, :_var, Symbol()))...,
    m.start, m.stop, m.every, Ref(0.0), φ)

_accumulate!(r::FieldRMS, α) =
    foreach((m, v, s, x) -> _rms!(m, v, s, x, α), _components(r.mean), _components(r.var), _components(r.rms), _components(r.source))

# weighted Welford update, d from the old mean; the incremental form keeps Float32 accurate over 1e6 samples
function _rms!(m, v, s, x, α)
    foreach_cell(m) do i
        @inbounds begin
            d = x[i] - m[i]
            m[i] += α*d
            v[i] += α*((1 - α)*d^2 - v[i])
            s[i] = sqrt(v[i])
        end
    end
end

outputs(RMS::FieldRMS) = (RMS.name => RMS.rms,)
accumulated_fields(m::FieldRMS) = (Symbol(m.name) => m.rms, Symbol(m.name, :_var) => m.var, Symbol(m.name, :_mean) => m.mean)

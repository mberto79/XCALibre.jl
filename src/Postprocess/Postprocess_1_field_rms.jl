export FieldRMS

struct FieldRMS{F,T,S,N} <: AbstractAccumulator
    field::F
    name::String
    mean::T
    mean_sq::T
    rms::T
    start
    stop
    every
    samples::N
    source::S
end

"""
    FieldRMS(
    #required arguments
    field;
    name::String,

    #optional keyword arguments
    start::Union{Real,Nothing},
    stop::Union{Real,Nothing},
    update_interval::Union{Real,Nothing})
Root mean square of the fluctuations of a field over the averaging window. Once created, should be passed to the `Configuration` object as an argument with keyword `postprocess`; the simulation allocates its fields when it is built.

# Input arguments 
- `field` the `VectorField` or `ScalarField`, e.g , `model.momentum.U`, or its name, e.g. `:U`.
- `name::String` the name/label of the field, e.g "U_rms", this is used only when exporting to .vtk format


# Optional arguments
- `start::Union{Real,Nothing}` optional keyword which specifies the start of the RMS calculation window, for **steady** simulations, this is in **iterations**, for **transient** simulations it is in **flow time**.   
- `stop::Union{Real,Nothing}` optional keyword which specifies the end iteration/time of the RMS calculation window. Default value is the last iteration/timestep. 
- `update_interval::Union{Real,Nothing}` optional keyword which specifies how often the RMS of the field is updated and stored (default value is 1 i.e RMS updates every timestep/iteration). Note that the frequency of writing the post-processed fields is specified by the `write_interval` in `Configuration`. 
"""
FieldRMS(field; name::AbstractString, start::Union{Real,Nothing}=nothing, stop::Union{Real,Nothing}=nothing,
    update_interval::Union{Real,Nothing}=nothing) =
    FieldRMS(field, String(name), nothing, nothing, nothing, start, stop, update_interval, nothing, nothing)

_bound(m::FieldRMS, φ) = FieldRMS(m.field, m.name, _like(φ), _like(φ), _like(φ), m.start, m.stop, m.every, Ref(0), φ)

function update!(RMS::FieldRMS, region)
    n = _next_sample!(RMS)
    for (m, s, r, f) ∈ zip(_components(RMS.mean), _components(RMS.mean_sq), _components(RMS.rms), _components(RMS.source))
        _update_running_mean!(m.values, f.values, n)
        _update_running_mean!(s.values, f.values .^ 2, n)
        z = zero(eltype(r.values))
        @. r.values = sqrt(max(s.values - m.values^2, z))
    end
end

outputs(RMS::FieldRMS) = (RMS.name => RMS.rms,)
accumulated_fields(m::FieldRMS) = (Symbol(m.name) => m.rms, Symbol(m.name, :_mean) => m.mean, Symbol(m.name, :_mean_sq) => m.mean_sq)

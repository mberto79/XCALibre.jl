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
    FieldRMS(field::Symbol; name="<field>_rms", start=nothing, stop=nothing, every=Iterations(1))

Root mean square of the fluctuations of the field `field` (e.g. `:U`) over the window `start` to `stop`
(`AtIteration(n)`, `AtTime(t)` or `nothing`), each time step weighted by its length (each iteration by one in
steady runs). It is written with the results as the field `name`. Given to `Simulation(model, config; monitors=...)`.
"""
FieldRMS(field; name=nothing, start=nothing, stop=nothing, every=nothing, update_interval=nothing) =
    FieldRMS(field, _default_name(name, field, "_rms"), nothing, nothing, nothing, start, stop,
        something(every, update_interval, Some(nothing)), nothing, nothing)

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

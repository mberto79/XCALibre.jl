export FieldRMS

struct FieldRMS <: AbstractAccumulator
    field::Symbol
    name::String
end

"""
    FieldRMS(field::Symbol; name="<field>_rms", start=nothing, stop=nothing, every=Iterations(1))

Root mean square of the fluctuations of the field `field` (e.g. `:U`) over the window `start` to `stop`
(`AtIteration(n)`, `AtTime(t)` or `nothing`), each time step weighted by its length (each iteration by one in
steady runs). It is written with the results as the field `name`. Given to `Simulation(model, config; monitors=...)`.
"""
FieldRMS(field::Union{Symbol,AbstractField}; name=nothing, schedule...) =
    Recorded(FieldRMS(_by_name(:FieldRMS, field), _default_name(name, field, "_rms")); schedule...)

fields(m::FieldRMS) = (f = FieldSpec(Like{m.field}; output=false); NamedTuple{(Symbol(m.name), Symbol(m.name, :_var), Symbol(m.name, :_mean))}(
    (FieldSpec(Like{m.field}), f, f)))
roles(::FieldRMS) = (:rms, :var, :mean)
_accumulate!(r::Bound{FieldRMS}, α) =
    foreach((m, v, s, x) -> _rms!(m, v, s, x, α), parts(r.mean), parts(r.var), parts(r.rms), parts(r.source))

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

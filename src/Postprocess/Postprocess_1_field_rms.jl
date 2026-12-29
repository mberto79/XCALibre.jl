export FieldRMS

struct FieldRMS{F} <: AbstractAccumulator
    field::F
    name::String
end

"""
    FieldRMS(field; name="<field>_rms", start=nothing, stop=nothing, every=Iterations(1))

Root mean square of the fluctuations (of each component) of the field `field`, a name (`:U`) or a formula of names, over the window `start` to `stop`
(`AtIteration(n)`, `AtTime(t)` or `nothing`), each time step weighted by its length (each iteration by one in
steady runs). It is written with the results as the field `name`. Given to `Simulation(model, config; monitors=...)`.
"""
FieldRMS(field::Union{Symbol,AbstractField}; name=nothing, schedule...) =
    Recorded(FieldRMS(_by_name(:FieldRMS, field), _default_name(name, field, "_rms")); schedule...)

fields(m::FieldRMS) = (f = FieldSpec(Like{:field}; output=false); NamedTuple{(Symbol(m.name), Symbol(m.name, :_var), Symbol(m.name, :_mean))}(
    (FieldSpec(Like{:field}), f, f)))
roles(::FieldRMS) = (:rms, :variance, :average)
@maths function add_sample!((; rms, variance, average, field)::FieldRMS, α)
    φ = quantity(field)
    variance .+= α*((1 - α)*squares.(φ - average) - variance)
    average .+= α*(φ - average)
    rms .= roots.(variance)
end
# of each component
@inline squares(x) = map(abs2, x)
@inline roots(x) = map(sqrt, x)

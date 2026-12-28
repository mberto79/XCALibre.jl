export ReynoldsStress

struct ReynoldsStress <: AbstractAccumulator
    field::Symbol
    name::String
end

"""
    ReynoldsStress(field::Symbol=:U; name="Reynolds_Stress", start=nothing, stop=nothing, every=Iterations(1))

Reynolds stress tensor of the velocity `field` over the window `start` to `stop` (`AtIteration(n)`, `AtTime(t)`
or `nothing`), each time step weighted by its length (each iteration by one in steady runs). It is written with
the results as the field `name`. Given to `Simulation(model, config; monitors=...)`.
"""
ReynoldsStress(field=:U; name="Reynolds_Stress", schedule...) =
    Recorded(ReynoldsStress(_by_name(:ReynoldsStress, field), String(name)); schedule...)

fields(m::ReynoldsStress) = NamedTuple{(Symbol(m.name), Symbol(m.name, :_mean))}(
    (FieldSpec(SymmetricTensorField; units=SI.velocity^2), FieldSpec(Like{:source}; output=false)))
roles(::ReynoldsStress) = (:stress, :mean)
setup(m::ReynoldsStress, state) = (_vector(m, state.source); invoke(setup, Tuple{AbstractAccumulator,Any}, m, state))
function add_sample!((; stress, mean, source)::Bound{ReynoldsStress}, α)
    @. stress += α*((1 - α)*square(source - mean) - stress)
    @. mean += α*(source - mean)
end
@inline square(u) = u*u' # the tensor u⊗u

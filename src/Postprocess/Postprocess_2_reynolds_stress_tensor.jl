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
    (FieldSpec(SymmetricTensorField; units=SI.velocity^2), FieldSpec(Like{:field}; output=false)))
roles(::ReynoldsStress) = (:stress, :average)
@maths function add_sample!((; stress, average, field)::ReynoldsStress, α)
    u = quantity(field)
    stress .+= α*((1 - α)*outer.(u - average) - stress)
    average .+= α*(u - average)
end
@inline outer(u) = u*u' # the tensor u⊗u

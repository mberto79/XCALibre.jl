export Qcriterion

struct Qcriterion{L<:MeshLocation} <: AbstractMonitor
    field::Symbol
    name::String
    location::L
end

"""
    Qcriterion(field::Symbol=:U; name="Q-criterion", location=AtNode(), start=nothing, stop=nothing, every=Iterations(1))

Q-criterion `½(|Ω|² - |S|²)` of the gradient of the velocity `field`, every `every` within the
window `start` to `stop` (`AtIteration(n)`, `AtTime(t)` or `nothing`), written with the results as the field
`name`. `location=AtNode()` evaluates Q at the nodes from the node values of the velocity gradient (each node the
mean of the cells around it), written as point data (VTK) or a point field (OpenFOAM); `AtCell()` in the cells.
Outside the window the field keeps its last value (zero before `start`). Given to `Simulation(model, config; monitors=...)`.
"""
Qcriterion(field::Union{Symbol,AbstractField}=:U; name="Q-criterion", location::MeshLocation=AtNode(), schedule...) =
    Recorded(Qcriterion(_by_name(:Qcriterion, field), String(name), location); schedule...)

fields(q::Qcriterion) = NamedTuple{(Symbol(q.name),)}((FieldSpec(_scalar_at(q.location); units=SI.frequency^2),))
_scalar_at(::AtCell) = ScalarField
_scalar_at(::AtNode) = NodeScalarField
dependencies(q::Qcriterion) = (∇U=grad(q.field),)
setup((; name, location)::Qcriterion, state) = (Q=state[Symbol(name)], G=_gradient_at(location, state.∇U, state.region))
_gradient_at(::AtCell, ∇U, region) = ∇U
_gradient_at(::AtNode, ∇U, region) = bind!(region, node(∇U.result))

# ½(|Ω|² - |S|²) of a velocity gradient
q_criterion(G) = (magsqr(skew(G)) - magsqr(symm(G)))/2

function update!((; Q, ∇U, G)::Bound{<:Qcriterion})
    refresh!(∇U)
    refresh!(G)
    @. Q = q_criterion(G)
end

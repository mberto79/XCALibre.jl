export Qcriterion

struct Qcriterion{L<:MeshLocation} <: AbstractMonitor
    field::Symbol
    name::String
    location::L
end

"""
    Qcriterion(field::Symbol=:U; name="Q-criterion", location=AtNode(), start=nothing, stop=nothing, every=Iterations(1))

Q-criterion `½(|Ω|² - |S|²)` of the velocity gradient the flow algorithm computes, every `every` within the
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
# Q reads the gradient the flow algorithm computes and marks as restart data (`gradU`), never computing it
function setup(q::Qcriterion, state)
    _vector(q, _source(q, state.region))
    gradU = restart_field(state.region, Symbol(:grad, q.field))
    gradU === nothing && throw(ArgumentError(
        "Qcriterion reads the velocity gradient of a flow algorithm: run it in a flow case"))
    (; Q=state[Symbol(q.name)], gradU=_gradient_at(q.location, gradU, state.region))
end
_gradient_at(::AtCell, gradU, region) = gradU
_gradient_at(::AtNode, gradU, region) = NodeView(gradU; region)
_current!(gradU) = gradU
_current!(gradU::NodeView) = (interpolate!(gradU); gradU.result)

# ½(|Ω|² - |S|²) of a velocity gradient
q_criterion(G) = (magsqr(skew(G)) - magsqr(symm(G)))/2

function update!((; Q, gradU)::Bound{<:Qcriterion})
    G = _current!(gradU)
    foreach_cell(i -> Q[i] = q_criterion(G[i]), Q)
end

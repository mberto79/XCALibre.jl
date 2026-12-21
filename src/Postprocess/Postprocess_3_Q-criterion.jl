export Qcriterion

struct Qcriterion{F,L<:MeshLocation,T,W} <: AbstractMonitor
    field::F
    name::String
    location::L
    start
    stop
    every
    Q::T
    work::W
end

"""
    Qcriterion(field::Symbol=:U; name="Q-criterion", location=AtNode(), start=nothing, stop=nothing, every=Iterations(1))

Q-criterion `½(|Ω|² - |S|²)` of the velocity gradient the flow algorithm computes, every `every` within the
window `start` to `stop` (`AtIteration(n)`, `AtTime(t)` or `nothing`), written with the results as the field
`name`. `location=AtNode()` evaluates Q at the nodes from the node values of the velocity gradient (each node the
mean of the cells around it), written as point data (VTK) or a point field (OpenFOAM); `AtCell()` in the cells.
Outside the window the field keeps its last value (zero before `start`). Given to `Simulation(model, config; monitors=...)`.
"""
function Qcriterion(field=:U; name="Q-criterion", start=nothing, stop=nothing, every=nothing,
        location::MeshLocation=AtNode())
    Qcriterion(_by_name(:Qcriterion, field), String(name), location, start, stop, every, nothing, nothing)
end

# Q reads the gradient the flow algorithm computes and marks as restart data (`gradU`), never computing it
function setup(q::Qcriterion, region)
    U = _vector_field(q, _monitor_field(region, q))
    gradU = restart_field(region, Symbol(:grad, q.field))
    gradU === nothing && throw(ArgumentError(
        "Qcriterion reads the velocity gradient of a flow algorithm: run it in a flow case"))
    Qcriterion(q.field, q.name, q.location, q.start, q.stop, q.every, shared_field(region, Symbol(q.name)),
        _work(q, U, gradU, region))
end
fields(q::Qcriterion{<:Any,AtCell}) = NamedTuple{(Symbol(q.name),)}((FieldSpec(ScalarField; units=SI.frequency^2),))
fields(q::Qcriterion{<:Any,AtNode}) = NamedTuple{(Symbol(q.name),)}((FieldSpec(NodeScalarField; units=SI.frequency^2),))
_work(q::Qcriterion{<:Any,AtCell}, U, gradU, region) = gradU
_work(q::Qcriterion{<:Any,AtNode}, U, gradU, region) = NodeView(gradU; region, bcs=hasproperty(region.numerics, :boundaries) ?
    region.numerics.boundaries : ())

# ½(|Ω|² - |S|²) of a velocity gradient
q_criterion(G) = (magsqr(skew(G)) - magsqr(symm(G)))/2

update!(QC::Qcriterion{F,AtNode}, region) where F = (interpolate!(QC.work); _q!(QC.Q, QC.work.result))
update!(QC::Qcriterion, region) = _q!(QC.Q, QC.work)

_q!(Q, G) = foreach_cell(i -> Q[i] = q_criterion(G[i]), Q)

outputs(QC::Qcriterion) = (QC.name => QC.Q,)

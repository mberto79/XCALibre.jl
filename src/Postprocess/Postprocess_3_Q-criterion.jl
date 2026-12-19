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
    Qcriterion(field::Symbol=:U; name="Q-criterion", location=AtCell(), start=nothing, stop=nothing, every=Iterations(1))

Q-criterion `½(|Ω|² - |S|²)` of the velocity gradient the flow algorithm computes, every `every` within the
window `start` to `stop` (`AtIteration(n)`, `AtTime(t)` or `nothing`), written with the results as the field
`name`. `location=AtCell()` evaluates Q in the cells; `AtNode()` at the nodes from the node values of the velocity
gradient (each node the mean of the cells around it), written as point data (VTK) or a point field (OpenFOAM).
Outside the window the field keeps its last value (zero before `start`). Given to `Simulation(model, config; monitors=...)`.
"""
function Qcriterion(field=:U; name="Q-criterion", start=nothing, stop=nothing, every=nothing, update_interval=nothing,
        location::MeshLocation=AtCell())
    field isa Union{Symbol,VectorField} || throw(ArgumentError("Unsupported field type: $(typeof(field))"))
    Qcriterion(field, String(name), location, start, stop, something(every, update_interval, Some(nothing)), nothing, nothing)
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
fields(q::Qcriterion{<:Any,AtCell}) = NamedTuple{Symbol.(q.name, ("", :_S2, :_Ω2))}((FieldSpec(ScalarField; units=SI.frequency^2),
    FieldSpec(ScalarField; output=false), FieldSpec(ScalarField; output=false)))
fields(q::Qcriterion{<:Any,AtNode}) = NamedTuple{(Symbol(q.name),)}((FieldSpec(NodeScalarField; units=SI.frequency^2),))
_work(q::Qcriterion{<:Any,AtCell}, U, gradU, region) = (; S2=shared_field(region, Symbol(q.name, :_S2)),
    Ω2=shared_field(region, Symbol(q.name, :_Ω2)), S=StrainRate(gradU, transpose(gradU), U))
_work(q::Qcriterion{<:Any,AtNode}, U, gradU, region) = NodeView(gradU; region, bcs=hasproperty(region.numerics, :boundaries) ?
    region.numerics.boundaries : ())

function update!(QC::Qcriterion{F,AtNode}, region) where F
    interpolate!(QC.work)
    launch!(_node_q!, length(QC.Q), QC.Q, QC.work.result)
end

@kernel inbounds=true function _node_q!(Q, G)
    i = @index(Global)
    g = G[i]
    S, Ω = (g + g')/2, (g - g')/2
    Q[i] = (sum(abs2, Ω) - sum(abs2, S))/2
end

function update!(QC::Qcriterion, region)
    (; S2, Ω2, S) = QC.work
    config = region.numerics
    magnitude2!(S2, S, config)
    Ω = Vorticity(S.U, S.gradU)
    magnitude2!(Ω2, Ω, config)
    QC.Q.values .= 0.5 .* (Ω2.values .- S2.values)
    return nothing
end

outputs(QC::Qcriterion) = (QC.name => QC.Q,)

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
    Qcriterion(
    #required arguments
    model.momentum.U; 

    #optional keyword arguments
    start::Union{Real,AtIteration,AtTime,Nothing},
    stop::Union{Real,AtIteration,AtTime,Nothing},
    update_interval::Union{Real,Iterations,TimeInterval,Nothing},
    location::MeshLocation)
Q-criterion `½(|Ω|² - |S|²)` of the velocity gradient the flow algorithm computes, over the calculation window. Once created, should be passed to the `Configuration` object as an argument with keyword `postprocess`; the simulation allocates its fields when it is built.

# Input arguments 
- `field`, must be `model.momentum.U` (or `:U`)

# Optional arguments
- `start::Union{Real,AtIteration,AtTime,Nothing}` optional keyword which specifies the start of the Q-criterion calculation window, for **steady** simulations, this is in **iterations**, for **transient** simulations it is in **flow time**.   
- `stop::Union{Real,AtIteration,AtTime,Nothing}` optional keyword which specifies the end iteration/time of the Q-criterion calculation window. Default value is the last iteration/timestep. 
- `location` `AtCell()` (default) evaluates Q in the cells; `AtNode()` evaluates it at the nodes from the node values of the velocity gradient (each node the mean of the cells around it), written as point data (VTK) or a point field (OpenFOAM). Nodes become the default in 0.8.0.
- `update_interval::Union{Real,Iterations,TimeInterval,Nothing}` optional keyword which specifies how often the Q-criterion is updated and stored (default value is 1 i.e Q-criterion updates every timestep/iteration). Note that the frequency of writing the post-processed fields is specified by the `write_interval` in `Configuration`. 

Q is only computed inside the window. Outside it the stored field keeps its last computed value (zero before `start`), and that value is what the post-processed output files contain.
"""
function Qcriterion(field; name::AbstractString="Q-criterion", start::Union{Real,AtIteration,AtTime,Nothing}=nothing,
        stop::Union{Real,AtIteration,AtTime,Nothing}=nothing, update_interval::Union{Real,Iterations,TimeInterval,Nothing}=nothing, location::MeshLocation=AtCell())
    field isa Union{Symbol,VectorField} || throw(ArgumentError("Unsupported field type: $(typeof(field))"))
    Qcriterion(field, String(name), location, start, stop, update_interval, nothing, nothing)
end

# Q reads the gradient the flow algorithm computes and marks as restart data (`gradU`), never computing it
function setup(q::Qcriterion, region)
    U = _vector_field(q, _monitor_field(region, q))
    gradU = restart_field(region, Symbol(:grad, q.field))
    gradU === nothing && throw(ArgumentError(
        "Qcriterion reads the velocity gradient of a flow algorithm: run it in a flow case"))
    Qcriterion(q.field, q.name, q.location, q.start, q.stop, q.every, _own(region, Symbol(q.name)),
        _q_work(q.location, q, U, gradU, region))
end
fields(q::Qcriterion) = (Q = Symbol(q.name); merge(NamedTuple{(Q,)}((FieldSpec(_q_type(q.location); units=SI.frequency^2),)),
    _q_extra(q.location, Q)))
_q_type(::AtCell) = ScalarField
_q_type(::AtNode) = NodeScalarField
_q_extra(::AtCell, Q) = NamedTuple{(Symbol(Q, :_S2), Symbol(Q, :_Ω2))}((FieldSpec(ScalarField; output=false), FieldSpec(ScalarField; output=false)))
_q_extra(::AtNode, Q) = (;)
_q_work(::AtCell, q, U, gradU, region) = (; S2=_own(region, Symbol(q.name, :_S2)), Ω2=_own(region, Symbol(q.name, :_Ω2)),
    S=StrainRate(gradU, transpose(gradU), U))
_q_work(::AtNode, q, U, gradU, region) = NodeView(gradU; region, bcs=hasproperty(region.numerics, :boundaries) ? region.numerics.boundaries : ())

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

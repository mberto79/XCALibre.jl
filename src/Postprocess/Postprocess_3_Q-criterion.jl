export Qcriterion

struct Qcriterion{T<:AbstractScalarField,T1,T2,V<:AbstractString,SR} <: AbstractMonitor
    Q::T
    S2::T1
    Ω2::T2
    name::V
    start
    stop
    every
    S::SR # the strain rate of the flow algorithm, set when the simulation is built
end

"""
    Qcriterion(
    #required arguments
    model.momentum.U; 

    #optional keyword arguments
    start::Union{Real,Nothing},
    stop::Union{Real,Nothing},
    update_interval::Union{Real,Nothing})
Constructor to allocate memory to store the Q-criterion over the calculation window. Once created, should be passed to the `Configuration` object as an argument with keyword `postprocess`

# Input arguments 
- `field`, must be `model.momentum.U`

# Optional arguments
- `start::Union{Real,Nothing}` optional keyword which specifies the start of the Q-criterion calculation window, for **steady** simulations, this is in **iterations**, for **transient** simulations it is in **flow time**.   
- `stop::Union{Real,Nothing}` optional keyword which specifies the end iteration/time of the Q-criterion calculation window. Default value is the last iteration/timestep. 
- `update_interval::Union{Real,Nothing}` optional keyword which specifies how often the Q-criterion is updated and stored (default value is 1 i.e Q-criterion updates every timestep/iteration). Note that the frequency of writing the post-processed fields is specified by the `write_interval` in `Configuration`. 

Q is only computed inside the window. Outside it the stored field keeps its last computed value (zero before `start`), and that value is what the post-processed output files contain.
"""
function Qcriterion(inputfield; name::String="Q-criterion", start::Union{Real,Nothing}=nothing,
        stop::Union{Real,Nothing}=nothing, update_interval::Union{Real,Nothing}=nothing)
    inputfield isa VectorField || throw(ArgumentError("Unsupported field type: $(typeof(inputfield))"))
    m = inputfield.mesh
    Qcriterion(ScalarField(m), ScalarField(m), ScalarField(m), name, start, stop, update_interval, nothing)
end

# Q on the velocity gradient the algorithm computed, as today; the adapter binds it (interim until models declare gradients, 7a)
with_strain(q::Qcriterion, S) = Qcriterion(q.Q, q.S2, q.Ω2, q.name, q.start, q.stop, q.every, S)

update!(QC::Qcriterion{T,T1,T2,V,Nothing}, region) where {T,T1,T2,V} = throw(ArgumentError(
    "Qcriterion reads the velocity gradient of a flow algorithm: run it in a flow case"))
function update!(QC::Qcriterion, region)
    S = QC.S
    config = region.numerics
    magnitude2!(QC.S2, S, config)
    Ω = Vorticity(S.U, S.gradU)
    magnitude2!(QC.Ω2, Ω, config)
    QC.Q.values .= 0.5 .* (QC.Ω2.values .- QC.S2.values)
    return nothing
end

outputs(QC::Qcriterion) = (QC.name => QC.Q,)

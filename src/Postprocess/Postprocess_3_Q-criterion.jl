export Qcriterion

struct Qcriterion{F,T,W} <: AbstractMonitor
    field::F
    name::String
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
    start::Union{Real,Nothing},
    stop::Union{Real,Nothing},
    update_interval::Union{Real,Nothing})
Q-criterion `½(|Ω|² - |S|²)` of the velocity gradient the flow algorithm computes, over the calculation window. Once created, should be passed to the `Configuration` object as an argument with keyword `postprocess`; the simulation allocates its fields when it is built.

# Input arguments 
- `field`, must be `model.momentum.U` (or `:U`)

# Optional arguments
- `start::Union{Real,Nothing}` optional keyword which specifies the start of the Q-criterion calculation window, for **steady** simulations, this is in **iterations**, for **transient** simulations it is in **flow time**.   
- `stop::Union{Real,Nothing}` optional keyword which specifies the end iteration/time of the Q-criterion calculation window. Default value is the last iteration/timestep. 
- `update_interval::Union{Real,Nothing}` optional keyword which specifies how often the Q-criterion is updated and stored (default value is 1 i.e Q-criterion updates every timestep/iteration). Note that the frequency of writing the post-processed fields is specified by the `write_interval` in `Configuration`. 

Q is only computed inside the window. Outside it the stored field keeps its last computed value (zero before `start`), and that value is what the post-processed output files contain.
"""
function Qcriterion(field; name::AbstractString="Q-criterion", start::Union{Real,Nothing}=nothing,
        stop::Union{Real,Nothing}=nothing, update_interval::Union{Real,Nothing}=nothing)
    field isa Union{Symbol,VectorField} || throw(ArgumentError("Unsupported field type: $(typeof(field))"))
    Qcriterion(field, String(name), start, stop, update_interval, nothing, nothing)
end

# Q reads the gradient the flow algorithm computes and marks as restart data (`gradU`), never computing it
function setup(q::Qcriterion, region)
    U = _vector_field(q, _monitor_field(region, q))
    gradU = restart_field(region, Symbol(:grad, q.field))
    gradU === nothing && throw(ArgumentError(
        "Qcriterion reads the velocity gradient of a flow algorithm: run it in a flow case"))
    m = U.mesh
    S = StrainRate(gradU, transpose(gradU), U)
    Qcriterion(q.field, q.name, q.start, q.stop, q.every, ScalarField(m), (; S2=ScalarField(m), Ω2=ScalarField(m), S))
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

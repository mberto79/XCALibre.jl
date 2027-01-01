export ReynoldsStress

struct ReynoldsStress{F,T,T2,S,N} <: AbstractAccumulator
    field::F
    name::String
    mean::T
    rs::T2
    start
    stop
    every
    weight::N
    source::S
end

"""
    ReynoldsStress(
    #required arguments
    model.momentum.U; 

    #optional keyword arguments
    start::Union{Real,AtIteration,AtTime,Nothing},
    stop::Union{Real,AtIteration,AtTime,Nothing},
    update_interval::Union{Real,Iterations,TimeInterval,Nothing})
Reynolds Stress Tensor over the calculation window, each time step weighted by its length (each iteration by one in steady runs). Once created, should be passed to the `Configuration` object as an argument with keyword `postprocess`; the simulation allocates its fields when it is built.

# Input arguments 
- `field`, must be `model.momentum.U` (or `:U`)

# Optional arguments
- `start::Union{Real,AtIteration,AtTime,Nothing}` optional keyword which specifies the start of the Reynolds Stress Tensor calculation window, for **steady** simulations, this is in **iterations**, for **transient** simulations it is in **flow time**.   
- `stop::Union{Real,AtIteration,AtTime,Nothing}` optional keyword which specifies the end iteration/time of the Reynolds Stress Tensor calculation window. Default value is the last iteration/timestep. 
- `update_interval::Union{Real,Iterations,TimeInterval,Nothing}` has no effect on the result: the tensor takes every time step (iteration) of its window. The frequency of writing the post-processed fields is specified by the `write_interval` in `Configuration`.
"""
function ReynoldsStress(field; name::AbstractString="Reynolds_Stress", start::Union{Real,AtIteration,AtTime,Nothing}=nothing,
        stop::Union{Real,AtIteration,AtTime,Nothing}=nothing, update_interval::Union{Real,Iterations,TimeInterval,Nothing}=nothing)
    field isa Union{Symbol,VectorField} || throw(ArgumentError("Unsupported field type: $(typeof(field))"))
    ReynoldsStress(field, String(name), nothing, nothing, start, stop, update_interval, nothing, nothing)
end

fields(m::ReynoldsStress) = NamedTuple{(Symbol(m.name), Symbol(m.name, :_mean))}(
    (FieldSpec(SymmetricTensorField; units=SI.velocity^2), FieldSpec(Like{_source(m)}; output=false)))
_bound(m::ReynoldsStress, φ, region) = ReynoldsStress(m.field, m.name, shared_field(region, Symbol(m.name, :_mean)),
    shared_field(region, Symbol(m.name)), m.start, m.stop, m.every, Ref(0.0), _vector_field(m, φ))

# weighted Welford update in one pass: rs' = rs + α((1 - α) d dᵀ - rs), d from the old mean
function _accumulate!(RS::ReynoldsStress, α)
    (; mean, rs, source) = RS
    b = 1 - α
    foreach_cell(mean.x) do i
        @inbounds begin
            d = source[i] - mean[i]
            m = mean[i] + α*d
            mean.x[i], mean.y[i], mean.z[i] = m[1], m[2], m[3]
            rs.xx[i] += α*(b*d[1]*d[1] - rs.xx[i])
            rs.xy[i] += α*(b*d[1]*d[2] - rs.xy[i])
            rs.xz[i] += α*(b*d[1]*d[3] - rs.xz[i])
            rs.yy[i] += α*(b*d[2]*d[2] - rs.yy[i])
            rs.yz[i] += α*(b*d[2]*d[3] - rs.yz[i])
            rs.zz[i] += α*(b*d[3]*d[3] - rs.zz[i])
        end
    end
end

outputs(RS::ReynoldsStress) = (RS.name => RS.rs,)
accumulated_fields(m::ReynoldsStress) = (Symbol(m.name) => m.rs, Symbol(m.name, :_mean) => m.mean)

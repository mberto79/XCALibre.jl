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
    ReynoldsStress(field::Symbol=:U; name="Reynolds_Stress", start=nothing, stop=nothing, every=Iterations(1))

Reynolds stress tensor of the velocity `field` over the window `start` to `stop` (`AtIteration(n)`, `AtTime(t)`
or `nothing`), each time step weighted by its length (each iteration by one in steady runs). It is written with
the results as the field `name`. Given to `Simulation(model, config; monitors=...)`.
"""
function ReynoldsStress(field=:U; name="Reynolds_Stress", start=nothing, stop=nothing, every=nothing, update_interval=nothing)
    field isa Union{Symbol,VectorField} || throw(ArgumentError("Unsupported field type: $(typeof(field))"))
    ReynoldsStress(field, String(name), nothing, nothing, start, stop, something(every, update_interval, Some(nothing)),
        nothing, nothing)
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

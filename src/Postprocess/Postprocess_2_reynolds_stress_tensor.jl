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
    (FieldSpec(SymmetricTensorField; units=SI.velocity^2), FieldSpec(Like{m.field}; output=false)))
roles(::ReynoldsStress) = (:rs, :mean)
_source(m::ReynoldsStress, region) = _vector(m, invoke(_source, Tuple{Any,Any}, m, region))

function _accumulate!(RS::Bound{ReynoldsStress}, α)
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

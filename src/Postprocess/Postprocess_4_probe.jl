export Probe

struct Probe{F,P} <: AbstractMonitor
    field::F
    point::P
    function Probe(field::Union{Symbol,AbstractField}, point::Union{AbstractVector,Tuple})
        length(point) == 3 || throw(ArgumentError("Probe: the point has 3 coordinates, also in 2D; got $point"))
        p = Tuple(point)
        (f = _by_name(:Probe, field); new{typeof(f),typeof(p)}(f, p))
    end
end
"""
    Probe(field, point; name="probe_<field>", format=CSV(), start=nothing, stop=nothing, every=Iterations(1))

The value of the field `field`, a name (`:p`) or a formula of names, in the cell whose centre is nearest `point` (3 coordinates, also in
2D), every `every` within the window `start` to `stop` (`AtIteration(n)`, `AtTime(t)` or `nothing`), written to
`postProcessing/<name>.csv` (`format`: `CSV()`, `TXT()` or `TextTable()`). The cell is found when the simulation is
built; on a distributed mesh the rank owning it samples the field and rank 0 writes the file.
"""
Probe
units(::Type{<:Probe}) = (point=SI.distance,)
dependencies(m::Probe) = (φ=m.field,)
function setup(m::Probe, (; region, φ))
    check_cells(m, φ)
    domain = mesh(region)
    index, best_centre = find_nearest_cell_index(Array(domain.cell_centre), SVector{3,Float64}(m.point...), domain)
    is_report_rank(domain) && @info "Nearest cell centre located at $best_centre "
    (; index)
end
row(m::Bound{<:Probe}) = _per_component(value_in(m.region, m.φ, m.index))
row_units(m::Bound{<:Probe}) = map(_ -> units_of(m.region, m.params.field), _per_component(value_like(m.φ)))
_per_component(x::Number) = (f=x,)
_per_component(x::StaticVector{3}) = (fx=x[1], fy=x[2], fz=x[3])

# Nearest owned cell centre, ties to the lowest mesh-wide cell id (the serial choice). `centres` are
# the cell centres on the host, `pmesh` the mesh with the ranks; index is 0 on the other ranks.
function find_nearest_cell_index(centres, vector_coords, pmesh)
    best_index = 0
    best_distance = Inf
    best_id = typemax(Int)
    @inbounds for i ∈ 1:n_owned_cells(pmesh)
        ctr = centres[i]
        distance = Float64((ctr[1] - vector_coords[1])^2 + (ctr[2] - vector_coords[2])^2 + (ctr[3] - vector_coords[3])^2)
        id = Int(global_cell_index(pmesh, i))
        if distance < best_distance || (distance == best_distance && id < best_id)
            best_distance = distance
            best_index = i
            best_id = id
        end
    end
    candidate = best_distance == global_min(best_distance, pmesh) ? best_id : typemax(Int)
    winner = global_min(candidate, pmesh) # collective: every rank must reach it
    owner = candidate < typemax(Int) && candidate == winner
    index = owner ? best_index : 0
    centre = owner ? Vector{Float64}(centres[index]) : zeros(3)
    best_centre = global_sum(centre, pmesh)

    return index, best_centre
end

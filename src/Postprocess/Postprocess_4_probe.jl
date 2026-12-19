export Probe

struct Probe{F,O,I,S} <: AbstractMonitor
    field::F
    point::SVector{3,Float64}
    name::Union{Nothing,String}
    format::O
    start
    stop
    every
    index::I
    source::S
end
"""
    Probe(field::Symbol, point; name="probe_<field>", format=CSV(), start=nothing, stop=nothing, every=Iterations(1))

The value of the field `field` (e.g. `:p`) in the cell whose centre is nearest `point` (3 coordinates, also in
2D), every `every` within the window `start` to `stop` (`AtIteration(n)`, `AtTime(t)` or `nothing`), written to
`postProcessing/<name>.csv` (`format`: `CSV()`, `TXT()` or `TextTable()`). The cell is found when the simulation is
built; on a distributed mesh the rank owning it samples the field and rank 0 writes the file.
"""
function Probe(field, point::AbstractVector; name=nothing, format=CSV(), start=nothing, stop=nothing, every=nothing)
    length(point) == 3 || throw(ArgumentError("Probe: the point has 3 coordinates, also in 2D; got $point"))
    Probe(field, SVector{3,Float64}(point...), name === nothing ? nothing : String(name), format, start, stop, every, nothing, nothing)
end
# the 0.7 form, until the migration
function Probe(field, mesh_cpu=nothing; location::AbstractVector, name::AbstractString, output=CSV(),
        start=nothing, stop=nothing, update_interval=nothing)
    Probe(field, location; name, format=output, start, stop, every=update_interval)
end

function setup(prb::Probe, region)
    φ = _monitor_field(region, prb)
    m = mesh(region)
    index, best_centre = find_nearest_cell_index(Array(m.cell_centre), prb.point, m)
    is_report_rank(m) && @info "Nearest cell centre located at $best_centre "
    Probe(prb.field, prb.point, prb.name, prb.format, prb.start, prb.stop, prb.every, index, φ)
end

update!(::Probe, region) = nothing

# only the rank owning the probed cell has index > 0; the others add zero to the sum over ranks
function row(prb::Probe{F,O,I,<:VectorField}, region) where {F,O,I}
    (; index) = prb
    field = prb.source
    TF = eltype(field.x.values)
    f = index > 0 ? TF[@allowscalar(field.x.values[index]), @allowscalar(field.y.values[index]),
        @allowscalar(field.z.values[index])] : zeros(TF, 3)
    f = allreduce(region, +, f)
    (fx=f[1], fy=f[2], fz=f[3])
end
function row(prb::Probe{F,O,I,<:ScalarField}, region) where {F,O,I}
    (; index) = prb
    field = prb.source
    (f=allreduce(region, +, index > 0 ? @allowscalar(field.values[index]) : zero(eltype(field.values))),)
end

# a named probe writes in the case directory, until 0.8.0
series_file(prb::Probe) = prb.name === nothing ? joinpath("postProcessing", Driver.monitor_name(prb) * Driver._extension(prb.format)) :
    prb.name * Driver._extension(prb.format)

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

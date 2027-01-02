export Probe

struct Probe{F,O,I,S} <: AbstractMonitor
    field::F
    point::SVector{3,Float64}
    name::String
    format::O
    start
    stop
    every
    index::I
    source::S
end
"""
    Probe(
    #required arguments
    field,
    mesh_cpu; 

    #required keyword arguments
    location::AbstractVector
    name::AbstractString

    #optional keyword arguments
    output
    start::Union{Real,AtIteration,AtTime,Nothing},
    stop::Union{Real,AtIteration,AtTime,Nothing},
    update_interval::Union{Real,Iterations,TimeInterval,Nothing})
Probes an internal field during runtime and writes it out to a .csv file. Once created, should be passed to the `Configuration` object as an argument with keyword `postprocess`. The nearest cell centre is found when the simulation is built; on a distributed mesh the rank owning it samples the field and rank 0 writes the file.

# Input arguments 
- `field`, the field you want to probe, such as `model.momentum.U`, or its name, e.g. `:U`
- `mesh_cpu`, optional and unused (until 0.8.0): the cell is found on the simulation's mesh

# Input Keyword arguments
- `location`, e.g `location = [1.0, 2.0, 0.0]` and must be a vector ∈ ℝ³ even for 2D simulations
- `name`, the name of the output file e.g `"Velocity probe at [1.0, 2.0, 3.0]"`

# Optional arguments
- `output` the format of the probe's file `<name>.csv`, `<name>.txt` or `<name>.dat` in the case directory: `CSV()` (default), `TXT()` or `TextTable()`
- `start::Union{Real,AtIteration,AtTime,Nothing}` optional keyword which specifies the start of the probe output window, for **steady** simulations, this is in **iterations**, for **transient** simulations it is in **flow time**.   
- `stop::Union{Real,AtIteration,AtTime,Nothing}` optional keyword which specifies the end iteration/time of the probe output window. Default value is the last iteration/timestep. 
- `update_interval::Union{Real,Iterations,TimeInterval,Nothing}` optional keyword which specifies how often the probe's field is output to file (default value is 1 i.e probe writes field value every iteration/timestep). 
"""
function Probe(field, mesh_cpu=nothing; location::AbstractVector, name::AbstractString, output=CSV(),
        start::Union{Real,AtIteration,AtTime,Nothing}=nothing, stop::Union{Real,AtIteration,AtTime,Nothing}=nothing, update_interval::Union{Real,Iterations,TimeInterval,Nothing}=nothing)
    length(location) == 3 || throw(ArgumentError("location must be a 3 element vector "))
    Probe(field, SVector{3,Float64}(location...), String(name), output, start, stop, update_interval, nothing, nothing)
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

# the file named by the probe, in the case directory, until 0.8.0
series_file(prb::Probe) = String(prb.name) * Driver._extension(prb.format)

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

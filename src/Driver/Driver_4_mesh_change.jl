export MeshChangeError, update_geometry!, rebind!

"""
    MeshChangeError(operation, reason)

Raised by `update_geometry!` and `rebind!` for a mesh change they do not support yet.
"""
struct MeshChangeError <: Exception
    operation::Symbol
    reason::String
end
Base.showerror(io::IO, e::MeshChangeError) = print(io, "MeshChangeError: ", e.operation, ": ", e.reason)

function _geometry_unsupported(m)
    m isa Union{Mesh2,Mesh3} || return "the domain is a $(nameof(typeof(m))); only serial meshes are supported"
    m.cell_volume isa Array || return "the mesh is on a device; only meshes in host memory are supported"
    nothing
end

"""
    update_geometry!(region)
    update_geometry!(sim::Simulation)

Recomputes the mesh geometry of `region` in place from its node coordinates (same topology, new
points) with `compute_geometry!`, then the data registered with `on_geometry!`.
Distributed meshes and meshes in device memory raise a `MeshChangeError`. The `Simulation`
method runs it on the simulation's hardware; between runs, the next run starts afresh (`start!`).
"""
function update_geometry!(region::Region)
    m = mesh(region)
    reason = _geometry_unsupported(m)
    reason === nothing || throw(MeshChangeError(:update_geometry!, reason))
    compute_geometry!(m)
    foreach(f -> f(), region.refresh)
    region
end
function update_geometry!(sim::Simulation)
    foreach(r -> _launched(() -> update_geometry!(r.region), r), sim.runs)
    start_afresh!(sim)
end

# the fields of `sim` start a run: no old level, flux or work array made before is read; its next run calls `start!`
function start_afresh!(sim::Simulation)
    sim.clock.history = 0
    sim.status === :running || (sim.status = :ready)
    sim
end

# what the case declared of the fields of its flow, which no component does when it is bound
function declare_flow!(region, r, algorithm)
    owned = union((keys(fields(c)) for c ∈ (algorithm, region_models(r.models)...))...)
    foreach(((n, spec),) -> n ∉ owned && haskey(r.fields, n) && (region.register.declared[n] = spec), r.register.declared)
end

"""
    rebind!(sim, domain, map=nothing)

Binds the algorithm of `sim` again on `domain`: the region is rebuilt around the same fields and
clock, its equations and operators are made again with the options `sim` was built with, and the old levels start afresh.
Only the domain `sim` already holds is supported, with no field `map`, and one region; a `MeshChangeError`
otherwise. Call it between runs.
"""
function rebind!(sim::Simulation, domain, map=nothing)
    sim.status === :running && throw(ArgumentError("rebind!: the run has started; call finish! first"))
    length(sim.runs) == 1 || throw(MeshChangeError(:rebind!, "a simulation of several regions is not supported yet"))
    run = only(sim.runs)
    r = run.region
    domain === r.domain || throw(MeshChangeError(:rebind!,
        "a new domain needs its fields mapped from the old one, which is not supported yet"))
    map === nothing || throw(MeshChangeError(:rebind!, "field maps are not supported yet"))
    region = Region(r.name, domain, r.clock, r.fields, r.numerics, r.models; r.scheme, values=physics_values(r.models))
    declare_flow!(region, r, run.algorithm.params)
    solver, log = _bind(region, run.algorithm.params, run.options, run.launch, last(marching(sim.time, pseudo_time(run.algorithm.params))))
    log = RunLog(run.log, getfield(log, :equations))
    restore_state!(solver.dt_control, checkpoint_state(run.algorithm.dt_control)) # not the clock's landed step
    union!(region.register, r.register) # the output list, the given fields and what the monitors registered
    levels = _launched(() -> time_levels(region, solver), run)
    typeof((solver, log, levels)) === typeof((run.algorithm, run.log, run.levels)) ||
        throw(MeshChangeError(:rebind!, "the new region gives parts of other types"))
    run.region, run.algorithm, run.log, run.levels = region, solver, log, levels
    foreach(rebind_monitor!, sim.monitors)
    start_afresh!(sim)
end

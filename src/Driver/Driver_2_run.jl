export Simulation, Output, start_run!, step!, finish!, run_summary

# NEW SECTION. Simulation

mutable struct RunState
    wall0::Float64
    step_wall::Float64      # wall time of the last step
    write_seconds::Float64  # wall time of the last write
    last_poll::Float64
    last_write_step::Int
    taken::Int              # steps taken in this run
    interrupt::Bool
    sigint::Bool            # the run changed exit_on_sigint
    bar::Any
    logio::Union{Nothing,IOStream}
    notes::Vector{String}   # lines for the log after its header (a restart)
end
RunState() = RunState(0.0, 0.0, 0.0, -Inf, -1, 0, false, false, nothing, nothing, String[])

# a region with what the driver steps it with: its bound algorithm, old levels, log and, for writing, its bound output
mutable struct RegionRun{R<:Region,A<:Bound,TL<:TimeLevels,L<:RunLog,LS}
    region::R
    algorithm::A
    levels::TL
    log::L
    const launch::LS # the LaunchSettings of its kernels, nothing for the defaults
    const options::NamedTuple # keywords of the case (petsc_options, forces)
    output::Any
    csvio::Union{Nothing,IOStream} # residuals.csv
    const csv_names::Vector{Symbol}
end
Base.getproperty(r::RegionRun, s::Symbol) = s === :name ? getfield(r, :region).name : getfield(r, s)

"""
    Simulation

A bound case: its regions (mesh, fields, clock), each with its bound algorithm and log, the run settings, output and
monitors. Built with `Simulation(model, config)` (one region) or `Simulation(; regions, interfaces)`, which bind
without running, and run with `run!(sim)` or step by step with `start_run!`, `step!` and `finish!`. After the run:
`sim[:U]` (a field), `sim.log.p.initial_residual` (one entry per iteration), `sim.clock.time`,
`sim.status` (`:converged`, `:max_iterations`, `:stopped`, `:interrupted`, `:diverged`,
`:non_finite`) and `run_summary(sim)`. With several regions `sim[:fluid => :T]`, `sim.log.fluid.T` and
`sim.regions.fluid`; a name only one region has needs no region. A component is read as a region is: `sim[:core => :T_out]`,
`sim.log.core`.
"""
mutable struct Simulation # no type parameters: the driver loop is compiled once, each region's part of it per region
    const runs::Vector{RegionRun} # in the order of the coupling loop
    const clock::Clock # that of every region
    const window::StepWindow # the step it solves
    const interfaces::Any # a BoundInterface each
    const components::Any # a ComponentRun each
    const coupling::Any # Monolithic or Partitioned
    const joint::Any # a JointFields for each set of equations the interfaces join
    const time::Any # Steady or Transient
    last_step::Int # `run!(sim; iterations, end_time)` moves both
    end_time::Union{Nothing,Float64}
    const stop_at::Any
    output::Any
    monitors::Any
    status::Symbol
    progress::Bool
    directory::String
    state::RunState
    due::NamedTuple # the schedules of the run (output, report, checkpoint) as their next due point
    checkpoint::Any
    restart::Any # nothing, LatestCheckpoint() or a checkpoint directory: read when the first run starts
end

const _OF_REGION = (:region, :algorithm, :levels, :launch, :options)
function Base.getproperty(sim::Simulation, s::Symbol)
    s === :regions && return NamedTuple(r.region.name => r.region for r ∈ sim.runs)
    s === :log && return length(sim.runs) == 1 && isempty(sim.interfaces) && isempty(sim.components) ? only(sim.runs).log : RunLogs(sim)
    s ∈ _OF_REGION && return getfield(only_run(sim, s), s)
    getfield(sim, s)
end
Base.propertynames(::Simulation) = (fieldnames(Simulation)..., :regions, :log, _OF_REGION...)
only_run(sim, what) = length(sim.runs) == 1 ? only(sim.runs) : throw(ArgumentError("sim.$what is that of a one-region " *
    "run; the regions of this one are $(_region_names(sim)): use sim.regions.$(first(sim.runs).region.name)"))
_region_names(sim) = join((r.region.name for r ∈ sim.runs), ", ")

# the logs of a run with several regions, interfaces and components, by name; a name of the only region needs no region
struct RunLogs
    logs::NamedTuple
    region::Union{Nothing,RunLog} # that of the only region
end
RunLogs(sim::Simulation) = RunLogs((; (x.name => x.log for x ∈ (sim.runs..., sim.interfaces..., sim.components...))...),
    length(sim.runs) == 1 ? only(sim.runs).log : nothing)
function Base.getproperty(l::RunLogs, s::Symbol)
    d, region = getfield(l, :logs), getfield(l, :region)
    haskey(d, s) && return d[s]
    !isnothing(region) && haskey(region, s) && return getproperty(region, s)
    throw(ArgumentError("the log has no entry $s; it has $(join(keys(d), ", ")), each the log of a region, interface or component"))
end
Base.propertynames(l::RunLogs) = keys(getfield(l, :logs))

# a field of a region, of a monitor (`U_mean`) or restart data; a bare name is that of the one region that has it
Base.getindex(sim::Simulation, name::Symbol) = _field(find_run(r -> !isnothing(lookup(r, name)), sim, name).region, name)
Base.getindex(sim::Simulation, x::Union{Pointwise,Equations.GradDescription}) = (changed_by_hand!(sim.region); Maths.values_of(sim.region, x)) # a formula of names
Base.getindex(sim::Simulation, (region, name)::Pair{Symbol,Symbol}) = _field(@something(find_component(sim, region), find_run(sim, region)).region, name)
function _field(r, name)
    f = lookup(r, name)
    isnothing(f) && throw(ArgumentError("the $(r.name === :main ? "simulation" : "region $(r.name)") has no field $name; it has " *
        join((keys(r.fields)..., first.(entries(r, :shared))...), ", ")))
    s = get(r.register.declared, name, nothing)
    s isa FieldSpec && !isnothing(s.of) ? at_every_face(r, f, lookup(r, s.of)) : f
end
# the face field a component declares of φ, of which the framework keeps the boundary faces, with its values between two cells too
function at_every_face(r, φf, φ)
    x = refresh_reads!(r, Maths.at_faces(r, φ))
    x === φf || foreach_face(f -> (@inbounds φf[f] = x[f]; nothing), φf)
    φf
end

# the run of the region `name`
function find_run(sim, name::Symbol)
    i = findfirst(r -> r.region.name === name, sim.runs)
    isnothing(i) && throw(ArgumentError("no region $name; the regions are $(_region_names(sim))"))
    sim.runs[i]
end
# the run of the one region with `name` (a field or patch, for which `has(region)`); of one region, that region
function find_run(has, sim, name)
    length(sim.runs) == 1 && return only(sim.runs)
    found = filter(r -> has(r.region), sim.runs)
    length(found) == 1 && return only(found)
    throw(ArgumentError(isempty(found) ? "no region has $(repr(name)); the regions are $(_region_names(sim))" :
        "$(repr(name)) is in several regions: give one of $(join((":$(r.region.name) => $(repr(name))" for r ∈ found), ", "))"))
end

# the region a query is about and what it names there: `:fluid => :wall`, or a name only one region `has`
of_region(has, r::Region, x) = r, x
of_region(has, sim, (region, x)::Pair{Symbol}) = find_run(sim, region).region, x
of_region(has, sim, x) = find_run(r -> has(r, x), sim, x).region, x
has_field(r, x) = all(n -> n ∈ Equations.GEOMETRY || !isnothing(lookup(r, n)), _symbols(x))
has_patch(r, x) = (names = [b.name for b ∈ _boundaries(mesh(r))]; all(∈(names), _symbols(x)))
_symbols(x::Symbol) = (x,)
_symbols(x::Pointwise) = field_names(x)
_symbols(x::Union{Tuple,AbstractVector}) = Iterators.flatten(map(_symbols, x))
_symbols(x) = ()

Base.show(io::IO, sim::Simulation) = print(io, "Simulation(", join((nameof(typeof(r.algorithm.params)) for r ∈ sim.runs), ", "),
    ", status=:", sim.status, ", step=", sim.clock.step, ", time=", sim.clock.time, ")")

transient(sim) = sim.time isa Transient
# whether the equations of a region step: in time, or in the pseudo-time of a steady algorithm
steps(r::Region) = !(r.scheme isa SteadyState)
# the quantities the equations of a bound region carry; what a midpoint advance derives: the derived fields of the
# models, then the algorithm's own
function time_levels(region, solver)
    h, s = region.history, implicit_scheme(region.scheme)
    equations = filter(e -> e isa Equation, region.equations)
    foreach(e -> _has_matrix(e) || explicit!(h, e.unknown), equations)
    s isa AlphaScheme && foreach(e -> starts_from_solves!(h, e), equations)
    levels = TimeLevels(h, s; derive=() -> (foreach(advanced!, solver.models); advanced!(solver)))
    h.stepped[] = true
    levels
end

"""
    RegionRun(region, algorithm; time, options=(;), launch=nothing)

Binds `algorithm` and the models of `region`, whose `scheme` is that of `time`, for the driver: their fields are made, and the first
reading of their functions makes every equation and operator that these name. `options`: the keywords of the case (`petsc_options`, `forces`).
"""
function RegionRun(region::Region, algorithm::AbstractAlgorithm; time, options::NamedTuple=(;), launch=nothing)
    scheme, mode = marching(time, pseudo_time(algorithm))
    region.scheme == scheme || throw(ArgumentError("the region has the time scheme $(region.scheme) and the run $scheme"))
    outer_loops(time) <= _max_passes(region, algorithm) || throw(ArgumentError("$(nameof(typeof(algorithm))) takes at most " *
        "outer_loops = $(_max_passes(region, algorithm)) with $(region.scheme) (got $(outer_loops(time)))"))
    steps(region) && iszero(region.clock.dt) && (region.clock.dt = first_step(time)) # a clock made without a step
    solver, log = _bind(region, algorithm, options, launch, mode)
    levels = _launched(() -> time_levels(region, solver), launch)
    RegionRun(region, solver, levels, log, launch, options, nothing, nothing, Symbol[])
end

"""
    Simulation(region, algorithm; time, options=(;), launch=nothing, settings...)
    Simulation(runs; time, interfaces=[], components=[], coupling=Monolithic(), output=nothing, monitors=nothing, stop_at=nothing,
        report=Iterations(10), progress=false, directory=pwd(), checkpoint=nothing, restart=nothing, overwrite=false)

The simulation of bound regions (`RegionRun`s with one clock, in the order they are solved), or of `algorithm` bound on
one. `interfaces` couple them and `components`, in the loop `coupling`. `monitors`, a
collection of `AbstractMonitor`s, are bound to their region and kept with their schedules. `checkpoint`, a `Checkpoint`, writes
checkpoints; `restart` (`LatestCheckpoint()` or a checkpoint directory) continues the run from one when it starts. With
output on, a `directory` holding the files of another run (`log.txt`, `case.json`) is an error unless the run restarts
or `overwrite=true`.
"""
Simulation(region::Region, algorithm::AbstractAlgorithm; time, options::NamedTuple=(;), launch=nothing, settings...) =
    Simulation(RegionRun[RegionRun(region, algorithm; time, options, launch)]; time, settings...)
function Simulation(runs::Vector{RegionRun}; time::AbstractRunTime, interfaces=(), components=(), coupling=Monolithic(), output=nothing,
        monitors=nothing, stop_at::Union{Nothing,WallTime}=nothing, report::Union{Nothing,AbstractSchedule}=Iterations(10), progress::Bool=false,
        directory::AbstractString=pwd(), checkpoint=nothing, restart=nothing, overwrite::Bool=false)
    clock = _shared_clock(runs, time isa Transient)
    isempty(interfaces) && isempty(components) || foreach(r -> _check_coupling(r, coupling), runs)
    _check_adaptive(time, runs, components)
    share_time_step!(runs, components)
    region = first(runs).region
    _check_overwrite(region, output, directory, restart, overwrite)
    # after binding: a refused case writes nothing
    foreach(r -> r.output = _launched(() -> _open(output, r.region, directory, _folder(runs, r)), r), runs)
    due = (output=due_from(_every(output), clock), report=due_from(report, clock),
        checkpoint=due_from(_every(checkpoint), clock))
    sim = Simulation(runs, clock, StepWindow(clock), interfaces, components, coupling, joint_fields(coupling, runs, interfaces), time, time.iterations, end_time(time), stop_at, output, (), :ready,
        progress, String(directory), RunState(), due, _checkpointing(checkpoint), _check_restart(restart))
    sim.monitors = _bind_monitors(monitors, sim)
    _watch!(sim.monitors, time.stop_when)
    _check_tolerances(sim)
    sim
end

# the folder of a region's files: its name with several regions
_folder(runs, r) = length(runs) == 1 ? "" : String(r.region.name)
_folder(sim::Simulation, r) = _folder(sim.runs, r)

# an explicit scheme advances the state in a pass, so it takes one per step
_max_passes(region, algorithm) = region.scheme isa AbstractIntegrator ? 1 : max_outer_loops(typeof(algorithm))
_check_coupling(r, coupling) = _max_passes(r.region, r.algorithm.params) == 1 && coupling.passes > 1 && throw(ArgumentError(
    "$(nameof(typeof(r.algorithm.params))) advances the solution in each pass: it is coupled with `passes=1`"))

# an adaptive step that nothing moves would stay at the first one
function _check_adaptive(time, runs, components)
    time isa Transient && time.dt isa Adaptive || return
    any(r -> _holds_step(r.algorithm.dt_control) || !isempty(r.algorithm.dt_control.limits), runs) || any(c -> !isempty(step_limits(c.model)), components) ||
        throw(ArgumentError("nothing in this case sets an adaptive step: give a number, or `tolerance` with TRBDF2(), ESDIRK3() or ESDIRK4()"))
end

# the residuals `Converged` names are those of the case
function _check_tolerances(sim)
    names = unique(Iterators.flatten(((e.name for e ∈ r.region.equations if e isa Equation), (n for m ∈ (r.algorithm, r.algorithm.models...) for n ∈ keys(residuals(m)))) for r ∈ sim.runs) |> Iterators.flatten)
    for c ∈ sim.time.stop_when
        c isa Converged || continue
        bad = setdiff(keys(c.residuals), names, _state_names(sim))
        isempty(bad) || throw(ArgumentError("Converged($(first(bad))=...): the case solves no $(first(bad)); it solves $(join(names, ", "))"))
    end
end
_state_names(sim) = [n for r ∈ sim.runs for e ∈ r.region.equations if e isa Equation && e.unknown isa StateField for n ∈ keys(e.unknown.fields)]

# one clock and one time scheme for every region; in a steady run, for those that march in pseudo-time
function _shared_clock(runs, transient)
    clock = first(runs).region.clock
    all(r -> r.region.clock === clock, runs) || throw(ArgumentError("the regions of a simulation share one clock"))
    length(runs) == 1 && return clock
    schemes = [r.levels.scheme for r ∈ runs if steps(r.region) || transient]
    allequal(schemes) || throw(ArgumentError("the regions step together with one time scheme; given " *
        join(("$(r.region.name): $(nameof(typeof(s)))" for (r, s) ∈ ((r, r.levels.scheme) for r ∈ runs)), ", ")))
    clock
end

# NEW SECTION. Support checked at bind

function _check_writes(A, region)
    for n ∈ writes(A)
        haskey(region.fields, n) || throw(ArgumentError("$(nameof(A)) writes `$n`, which no part of the region " *
            "declares: give the part that owns it (the region has $(join(keys(region.fields), ", ")))"))
    end
end

function _check_slot(algorithm, model)
    s, A = slot(algorithm, model), typeof(algorithm)
    s ∈ slots(A) && return nothing
    throw(ArgumentError("$(model_name(model)) is updated at $(nameof(typeof(s)))(), which $(nameof(A)) does not " *
        "have: give At(slot, model) with one of " * join(("$(nameof(typeof(x)))()" for x ∈ slots(A)), ", ")))
end

# the run log holds the equations that the first reading makes
function _bind(region, algorithm, options, launch, mode)
    _check_writes(typeof(algorithm), region)
    given = region_models(region.models)
    foreach(m -> _check_slot(algorithm, m), given)
    solving = (PETSC_OPTIONS => get(options, :petsc_options, ""), SOLVER_REGION => region.name)
    binding(f) = _launched(() -> with(f, solving...), launch)
    mine, own = binding(() -> (own_fields!(algorithm, region), map(m -> own_fields!(m, region), given)))
    flux_restart_data!(region)
    b = binding(() -> define!(bind_component(algorithm, region, mine)))
    parts, cache = getfield(b, :parts), b.cache
    solved = copy(region.equations) # by the algorithm itself
    models = binding(() -> map((m, own) -> bind_component(m, region, own), given, own))
    binding(() -> foreach(define_model!, models))
    binding(() -> face_values!(region))
    warn_lagged_reads(algorithm, models)
    _check_petsc_keys(get(options, :petsc_options, ""), region)
    check_sources(region)
    check_settings(region.numerics, filter(e -> e isa Equation, region.equations), keys(region.default_schemes))
    solver = Bound(algorithm, (; parts..., models), region, cache)
    steps(region) && foreach(e -> e isa Equation && step_quantities!(region.history, e), solved)
    dt_control = steps(region) ? _launched(() -> time_step_control(solver, mode), launch) : nothing
    Bound(algorithm, (; getfield(solver, :parts)..., dt_control), region, cache), RunLog{typeof(region.clock.time)}(region.name, (region.equations...,))
end

# the values at the faces that a component declares of its fields (`Uf` of `U`), current for whoever reads them by name, a condition too
face_values!(r) = foreach(s -> s isa FieldSpec && !isnothing(s.of) && Maths.at_faces(r, lookup(r, s.of)), values(r.register.declared))

# the face fluxes the flow and the models store: what a restart takes as they are, the one continuity constrains as `phi`
function flux_restart_data!(region)
    flow = isnothing(region.models) || isnothing(region.models.flow) ? nothing : conserved_flux(params(region.models.flow))
    for (n, φ) ∈ pairs(region.fields)
        φ isa FaceScalarField && (field_units(region, n) ∈ (SI.volume_flux, SI.mass_flux) || _kept_for_the_next_step(region, n)) && restart_data!(region, n === flow ? :phi : n, φ; oriented=true)
    end
end

_kept_for_the_next_step(region, n) = (s = get(region.register.declared, n, nothing); s isa FieldSpec && s.restart)

# every entry of the case has an effect; a region bound without a configuration has none
check_settings(::Nothing, equations, others) = nothing
function check_settings((; schemes, solvers), equations, others)
    foreach((s, known) -> check_read(s, [e.name for e ∈ equations], known), (schemes, solvers), (others, ()))
    foreach(e -> _warn_unused(own_entry(schemes, e.name), e), equations)
end
# a convection scheme that no term of its equation takes
_warn_unused(::Nothing, e) = nothing
function _warn_unused(s::Schemes, e)
    of_terms = [nameof(typeof(t.type.scheme)) for t ∈ map(unmarked, e.eqn.model.terms) if t.type isa Divergence]
    s.divergence isa Linear || nameof(typeof(s.divergence)) ∈ of_terms || @warn "`schemes.$(e.name)`: `divergence` has no effect, " *
        (isempty(of_terms) ? "the equation of $(e.name) has no convection" : "the algorithm convects $(e.name) with $(join(of_terms, ", "))")
end

# per-equation PETSc options name an equation of the region or one with its own solver settings (the wall distance)
_check_petsc_keys(o, region) = nothing
function _check_petsc_keys(o::NamedTuple, region)
    names = unique((:all, keys(region.numerics.solvers)..., (e.name for e ∈ region.equations if hasproperty(e, :name))...))
    bad = setdiff(keys(o), names)
    isempty(bad) || throw(ArgumentError("petsc_options: no equation named $(join(bad, ", ")); give one of $(join(names, ", "))"))
end

_launched(f, launch) = launch === nothing || LAUNCH[] === launch ? f() : with_launch(f, launch)
_launched(f, run::RegionRun) = _launched(f, run.launch)

# NEW SECTION. Run settings

_output_on(sim) = sim.output !== nothing
_mesh(sim) = mesh(first(sim.runs).region) # every region is on the same ranks
_report_rank(sim) = is_report_rank(_mesh(sim))
is_root(sim::Simulation) = _report_rank(sim)
_device_time(sim) = device_time(_get_backend(_mesh(sim)))


# NEW SECTION. The loop

"""
    run!(sim::Simulation; iterations=nothing, end_time=nothing)

Runs `sim` until a stop (iteration or time limit, convergence, `STOP` file, wall time, Ctrl-C, a
non-finite residual) and writes the final state. Called again it continues the run: `iterations=n` for `n` more
iterations or time steps, `end_time=t` to that time.
"""
function run!(sim::Simulation; extension...)
    start_run!(sim; extension...)
    try
        while sim.status === :running
            _launched_step!(sim)
        end
    catch e
        sim.status = e isa InterruptException ? :interrupted : :error
        e isa InterruptException || rethrow()
    finally
        finish!(sim)
    end
    sim
end

"""
    start_run!(sim; iterations=nothing, end_time=nothing)

Starts a run, with new limits if given (see [`run!`](@ref)): on the first run only, reads the checkpoint `restart` names, then computes what the
first iteration reads (`start!` of the algorithm), and puts the checkpoint's state back over it; a
later run continues from the state the last one left. Then opens the log files and holds Ctrl-C until
the end of each iteration. After fields are changed by hand between runs, `rebind!` makes the next run
start from them.
"""
function start_run!(sim::Simulation; iterations=nothing, end_time=nothing)
    sim.status === :running && throw(ArgumentError("start_run!: the run has started; call step! or finish!"))
    st = sim.state
    st.wall0 = _device_time(sim)
    st.last_write_step = -1
    st.interrupt = false
    sim.state.taken = 0
    sim.checkpoint === nothing || (sim.checkpoint.last_wall = time())
    if sim.status === :ready
        s = _restart_source(sim)
        sim.restart = nothing # read once: a later start afresh (rebind!, update_geometry!) keeps its fields
        _start_up!(sim, _put_fields!(sim, s)) # start! computes from the restored fields what the source lacks
        _resume!(sim, s)
        start_time_step!(sim, isnothing(s))
        _write_case!(sim)
    end
    _extend!(sim, iterations, end_time)
    Base.exit_on_sigint(false)
    st.sigint = true
    _open_files!(sim)
    _start_series!(sim)
    sim.status = _limit_reached(sim) ? :max_iterations : :running
    sim
end

# the limits of the run counted from where it stands; the one that is not given does not end it
_extend!(sim, ::Nothing, ::Nothing) = nothing
function _extend!(sim, iterations, end_time)
    isnothing(end_time) || transient(sim) || throw(ArgumentError("run!: a steady run has no `end_time`; give `iterations`"))
    sim.last_step = isnothing(iterations) ? typemax(Int) : sim.clock.step + iterations
    sim.end_time = isnothing(end_time) ? nothing : to_si(end_time, SI.time, "`end_time`")
end

# what the first iteration reads: `given`, per region, the fields the case or restart source gave (nothing: the whole state)
function _start_up!(sim, given)
    foreach(c -> _launched(() -> start_values!(c), first(sim.runs)), sim.components)
    foreach(s -> _on_side(send_initial!, sim, s), _sides(sim))
    foreach((r, g) -> _launched(() -> start_up!(r.region, r.algorithm, g), r), sim.runs, given)
end
function start_up!(region, solver, given)
    changed_by_hand!(region)
    exchange!(region, cell_fields(region))
    prepare_boundaries!(region)
    foreach(start!, solver.models)
    all_current!(region)
    start!(solver)
    all_current!(region)
    isnothing(given) || start_derived!(solver, given)
    all_current!(region)
end

# a cell field set by hand on owned cells only reaches the ghosts before the first iteration reads them: one message
cell_fields(region) = Tuple(φ for φ ∈ values(region.fields) if φ isa Union{ScalarField,VectorField,TensorField,SymmetricTensorField})

# the derived fields of the models, those the case gave kept; the algorithm's after a field made (start! made its own)
function start_derived!(solver, given)
    made = map(solver.models) do m
        d = derived_fields(m)
        kept = [φ => copy.(arrays(φ)) for (n, φ) ∈ pairs(m.region.fields) if n ∈ d && n ∈ given]
        !isempty(kept) && length(kept) == length(d) && return false
        derived!(m)
        foreach(((φ, x),) -> (foreach(copyto!, arrays(φ), x); Fields.wrote!(φ)), kept)
        isempty(kept) || start!(m) # what follows from the fields given
        !isempty(d)
    end
    any(made) && derived!(solver)
end
# the cell fields a model derives from its solved ones: what its derived! makes for the first iteration
derived_fields(m) = (s = fields(m.params); Tuple(n for n ∈ keys(s) if _derived(s[n])))
_derived(f::FieldSpec{F}) where F = !f.solved && F <: Union{ScalarField,VectorField}
_derived(f) = false

"""
    step!(sim; dt=nothing)

One time step (one outer iteration of a steady run): clock, the algorithm's passes, log, report,
monitors, stop checks and scheduled writes. `dt` replaces the time step of a transient run.
"""
step!(sim::Simulation; dt=nothing) = (foreach(r -> changed_by_hand!(r.region), sim.runs); _launched_step!(sim, dt))
_launched_step!(sim, dt=nothing) = _launched(() -> _step!(sim, dt), first(sim.runs))
# whoever drives the run may have written into the fields: what follows from them is made again
changed_by_hand!(region) = foreach(φ -> (t = Fields.track(φ); isnothing(t) || isnothing(t.maker) && (t.writes += 1)), values(region.fields))
function _step!(sim, dt)
    sim.status === :running || throw(ArgumentError("step!: the run is not running (status :$(sim.status))"))
    t0 = _device_time(sim)
    _held(sim) do
        before = isnothing(dt) ? retry_state(sim) : nothing
        begin_step!(sim; dt)
        solve_step!(sim)
        tries = 1
        while isnothing(dt) && !accept_step!(sim, before, tries)
            tries += 1
            solve_step!(sim)
        end
        end_step!(sim)
    end
    finite = mapfoldl(r -> record!(r.log, r.algorithm, sim.clock.step)::Bool, &, sim.runs)
    finite &= mapfoldl(x -> record!(x, sim.clock.step), &, (sim.interfaces..., sim.components...); init=true)
    sim.state.step_wall = _device_time(sim) - t0
    _report!(sim)
    _update_monitors!(sim)
    flags = poll_stops(sim)
    finite && _write!(sim, flags) # a non-finite step is written to failed/ at finish
    finite && _checkpoint!(sim, flags)
    sim.status = _status(sim, flags, finite)
    sim
end

# the region that sets the step: beside iterations of steady equations, one that marches in pseudo-time
_leading(sim) = something(findfirst(r -> steps(r.region), sim.runs), 1)
_scheme(sim) = sim.runs[_leading(sim)].levels.scheme

# the passes of the algorithms, at each stage of the time scheme
function solve_step!(sim::Simulation)
    s = _scheme(sim)
    for stage ∈ 1:n_stages(s)
        stage == 1 || next_stage!(sim, s, stage)
        isempty(sim.interfaces) && isempty(sim.components) ? foreach(r -> _launched(() -> iterate_region!(r.region, r.algorithm, outer_loops(sim.time)), r), sim.runs) :
            couple!(sim, stage)
    end
end
function next_stage!(sim::Simulation, s, stage)
    foreach(r -> _launched(() -> next_stage!(r.levels, sim.clock, stage), r), sim.runs)
    evaluate_at!(sim.window, sim.clock, s, stage)
end
# `sweep`: the iteration of the coupling loop
function iterate_region!(region, solver, outer_loops, sweep=1)
    region.passes.last = sweep*outer_loops
    for pass ∈ 1:outer_loops
        region.passes.current = (sweep - 1)*outer_loops + pass
        iterate_pass!(region, solver)
    end
    all_current!(region) # read by interfaces, monitors and output
end
function iterate_pass!(region, solver)
    update_models!(solver, BeforeFlow())
    prepare_boundaries!(region)
    iterated!(solver)
    all(_finite, region.equations) || return nothing # no model reads a diverged solution; the log stops the run
    update_models!(solver, AfterCorrection())
    last_pass(solver) || closes_pass(typeof(solver.params)) || return nothing
    update_models!(solver, AfterFlow())
    derived!(solver)
end
_finite(e) = true
_finite(e::Equation) = (h = e.state.history; isempty(h) || all(s -> isfinite(s.initial_residual), last(h)))

# Ctrl-C arriving inside `f` is held until `f` returns and noted, not thrown
function _held(f, sim)
    sim.state.sigint || return f()
    try
        disable_sigint(f)
    catch e
        e isa InterruptException || rethrow()
        sim.state.interrupt = true
    end
    nothing
end

"""
    begin_step!(sim)

Advances the clock by one step: the step count, the time step and the time. In a transient run it
then starts the step of each region's old levels (shift and predict, to tⁿ⁺ᵅᶠ under a midpoint scheme). Then
`begin_step!` of each boundary condition and model.
"""
function begin_step!(sim::Simulation; dt=nothing)
    c = sim.clock
    c.step += 1
    sim.state.taken += 1
    _advance_time!(sim, c, dt)
    _scheme(sim) isa SteadyState || start_step!(sim, _scheme(sim))
    foreach(r -> _launched(() -> begin_region_step!(r.region, r.algorithm), r), sim.runs)
    foreach(begin_step!, sim.components)
end
function start_step!(sim::Simulation, s)
    c, w = sim.clock, sim.window
    cold = open_step!(w, c, s)
    ratio = prediction_ratio!(w, c, s)
    foreach(r -> _launched(() -> begin_step!(r.levels, c, ratio, cold), r), sim.runs)
    foreach(r -> r.region.history.closed[] = false, sim.runs)
    evaluate_at!(w, c, s)
end
function begin_region_step!(region, solver)
    begin_boundaries_step!(region_boundaries(region), region.clock)
    for m ∈ solver.models
        foreach(v -> v isa NamedValue && keep_old!(v), values(getfield(m, :parts)))
        begin_step!(m)
    end
end

# the time an adaptive step lands on: the next write or the end of the run
_landing(sim) = min(_next_time(sim.due.output), something(sim.end_time, Inf))
function _advance_time!(sim, c, dt)
    stepping = !(_scheme(sim) isa SteadyState)
    # an iteration weighs one in time averages; the step is that of every region (next_time_step!)
    new_dt = stepping ? something(dt, step_dt(sim.runs[_leading(sim)].algorithm, _landing(sim)), c.dt) : one(c.dt)
    stepping && (c.dt_prev = c.history == 0 ? new_dt : c.dt)
    c.dt = new_dt
    c.time = transient(sim) ? c.time + new_dt : c.step
end

"""
    end_step!(sim)

After the last outer pass of a step: under a midpoint time scheme the levels advance to tⁿ⁺¹ (fields, rates and
constraints, and the clock); then the time step of the next step, from this step's Courant numbers.
"""
function end_step!(sim::Simulation)
    _scheme(sim) isa SteadyState || end_step!(sim, _scheme(sim))
    next_time_step!(sim)
end
function end_step!(sim::Simulation, s)
    c = sim.clock
    step = StepData(c)
    close_step!(sim.window, c, s)
    foreach(r -> r.region.history.closed[] = true, sim.runs)
    foreach(r -> _launched(() -> end_step!(r.levels, step, c, sim.window), r), sim.runs)
end

function _limit_reached(sim)
    c = sim.clock
    c.step >= sim.last_step && return true
    t_end = sim.end_time
    t_end !== nothing && c.time >= t_end - 1e-6*max(abs(c.dt), eps(typeof(c.time)))
end

function _status(sim, flags, finite)
    finite || return :non_finite
    flags & STOP_INTERRUPT != 0 && return :interrupted
    flags & STOP_REQUESTED != 0 && return :stopped
    any(s -> s isa Diverged && any(r -> diverged(r.log, s), sim.runs), sim.time.stop_when) && return :diverged
    stops = filter(s -> !(s isa Diverged), sim.time.stop_when)
    !isempty(stops) && all(s -> met(s, sim), stops) && return :converged
    _limit_reached(sim) ? :max_iterations : :running
end

"""
    finish!(sim)

Ends a run however it stopped: the final state is written (to `failed/` after a non-finite
residual), the log files get their footer and are closed, and Ctrl-C handling is restored.
"""
function finish!(sim::Simulation)
    st = sim.state
    sim.status === :running && (sim.status = :stopped)
    try
        _final_checkpoint!(sim)
        _finish_monitors!(sim)
        if _output_on(sim) && sim.state.taken > 0
            if sim.status === :non_finite
                _write_failed!(sim)
            elseif st.last_write_step != sim.clock.step
                _write_now!(sim)
            end
        end
    finally
        _close_series(sim)
        _close_files!(sim)
        _report_rank(sim) && isfile(joinpath(sim.directory, "STOP")) && rm(joinpath(sim.directory, "STOP"); force=true)
        if st.sigint
            Base.exit_on_sigint(!Base.isinteractive())
            st.sigint = false
        end
    end
    sim
end

# NEW SECTION. Stops

const STOP_INTERRUPT = 0x01
const STOP_REQUESTED = 0x02
const WRITE_REQUESTED = 0x04

"""
    poll_stops(sim)

The stop flags at the end of a step, the same on every rank: Ctrl-C (combined over ranks), and from
rank 0 the wall time, the `STOP` and `WRITE` files (read at most every two seconds).
"""
function poll_stops(sim::Simulation)
    st = sim.state
    mask = st.interrupt ? STOP_INTERRUPT : 0x00
    if _report_rank(sim)
        mask |= _wall_time_flag(sim, sim.stop_at) | _wall_checkpoint_flag(sim.checkpoint)
        now = time()
        if now - st.last_poll >= 2.0
            st.last_poll = now
            isfile(joinpath(sim.directory, "STOP")) && (mask |= STOP_REQUESTED)
            w = joinpath(sim.directory, "WRITE")
            isfile(w) && (rm(w; force=true); mask |= WRITE_REQUESTED)
        end
    end
    combine_flags(_mesh(sim), mask)
end

_wall_time_flag(sim, ::Nothing) = 0x00
function _wall_time_flag(sim, w::WallTime)
    st = sim.state
    time() - st.wall0 + st.write_seconds + st.step_wall >= w.seconds ? STOP_REQUESTED : 0x00
end

"""
    combine_flags(mesh, mask)

The stop flags combined over ranks (bitwise or); the mask itself on a serial mesh.
"""
combine_flags(mesh, mask::UInt8) = mask

# test hook: a Ctrl-C as the driver sees it
_interrupt!(sim::Simulation) = (sim.state.interrupt = true; sim)

# NEW SECTION. Schedules

# a schedule as the driver keeps it: the next iteration (Int) or time (float) it is due; a period
# counts from `origin`
mutable struct Due{S<:AbstractSchedule,T<:Real,O<:Real}
    schedule::S
    next::T
    origin::O
end
# kept from `clock` on
due_from(::Nothing, clock, origin=0) = nothing
due_from(s::Union{Iterations,TimeInterval}, clock, origin=zero(_period(s))) = Due(s, _after(s, clock, origin), origin)
due_from(s::AtIteration, clock, origin=0) = Due(s, s.n, origin)
due_from(s::AtTime, clock, origin=0) = Due(s, float(s.t), origin)

# round-off of the summed time steps does not delay a time schedule by a step
_position(::Union{Iterations,AtIteration}, c) = c.step
_position(::Union{TimeInterval,AtTime}, c) = c.time + 1e-6*abs(c.dt)
_period(s::Iterations) = s.n
_period(s::TimeInterval) = s.t
# the first point after the clock: origin plus the next multiple of a period, origin itself before it; a
# point is due once
_after(s::Union{Iterations,TimeInterval}, c, origin) =
    origin + (max(fld(_position(s, c) - origin, _period(s)), -1) + 1)*_period(s)
_after(::AtIteration, c, origin) = typemax(Int)
# the next point of a time schedule
_next_time(d::Due{<:Union{TimeInterval,AtTime}}) = d.next
_next_time(d) = Inf
_after(::AtTime, c, origin) = Inf

"""
    due!(d, clock)

Whether the schedule kept as `d` is due at `clock`; when it is, `d` moves on to its next point.
`nothing` is never due.
"""
function due!(d::Due, c)
    _position(d.schedule, c) >= d.next || return false
    d.next = _after(d.schedule, c, d.origin)
    true
end
due!(::Nothing, c) = false

# NEW SECTION. Output

"""
    Output(; format=VTK(), every=nothing, fields=:default, directory="results")

The field files of a simulation, `Simulation(model, config; output=Output(...))`: the fields of the parts
in `format` (`VTK()` or `OpenFOAM()`), every `every` (`Iterations(n)`, `TimeInterval(t)`; `nothing` writes the
final state only, and on a `WRITE` file), in `directory` under the case directory. `fields` picks some by name.
`output=nothing` writes no field files.
"""
struct Output{F,L,S,W}
    format::F
    fields::L
    every::S
    directory::String
    writer::W # of one region, made when the simulation is bound
end
Output(; format=VTK(), fields=:default, every=nothing, directory="results") =
    Output(format, fields === :default ? fields : Tuple(fields), every, String(directory), nothing)

_every(o::Output) = o.every
_every(o) = nothing
_directory(o::Output) = o.directory
_directory(o) = "."

# the output of one region with its writer, made in the output's directory (writers set up files there)
_open(o, region, case, folder) = o
function _open(o::Output, region, case, folder)
    w = cd(() -> initialise_writer(o.format, domain(region), folder), mkpath(joinpath(case, o.directory)))
    Output(o.format, o.fields, o.every, o.directory, w)
end

_marked(::Symbol, fields) = fields
_marked(names::Tuple, fields) = filter(f -> first(f) ∈ names, fields)

"""
    write_output!(output, sim, run)

Writes the fields of the region of `run`, a `RegionRun` of `sim`, now, in the current directory.
"""
function write_output!(o::Output, sim, run)
    r = run.region
    fields = _marked(o.fields, output_fields(run.algorithm, entries(r, :output)))
    write_results(r.clock.step, output_time(sim), domain(r), o.writer, r.numerics.boundaries, ((String(n), f, field_units(r, f)) for (n, f) ∈ fields)...)
    _write_monitor_outputs(sim, run)
end
_write_regions!(sim) = foreach(r -> _launched(() -> write_output!(r.output, sim, r), r), sim.runs)

# a WRITE request leaves the schedule as it is
function _write!(sim, flags)
    _output_on(sim) || return
    due = due!(sim.due.output, sim.clock)
    (due || flags & WRITE_REQUESTED != 0) && _write_now!(sim)
end

# the time the written files are named by; nothing names them by iteration
output_time(sim) = transient(sim) ? sim.clock.time : nothing

function _write_now!(sim)
    t = _device_time(sim)
    cd(() -> _write_regions!(sim), mkpath(joinpath(sim.directory, _directory(sim.output))))
    add_to_collection!([r.output.writer for r ∈ sim.runs], sim.clock.step, output_time(sim))
    sim.state.write_seconds = _device_time(sim) - t
    sim.state.last_write_step = sim.clock.step
end

function _write_failed!(sim)
    dir = mkpath(joinpath(sim.directory, "failed"))
    cd(() -> _write_regions!(sim), dir)
end

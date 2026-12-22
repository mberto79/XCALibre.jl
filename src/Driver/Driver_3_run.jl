export Simulation, Output, start_run!, step!, finish!, run_summary

# NEW SECTION. Simulation

mutable struct RunState
    wall0::Float64
    step_wall::Float64      # wall time of the last step
    write_seconds::Float64  # wall time of the last write
    last_poll::Float64
    last_write_step::Int
    interrupt::Bool
    sigint::Bool            # the run changed exit_on_sigint
    bar::Any
    logio::Union{Nothing,IOStream}
    csvio::Union{Nothing,IOStream}
    csv_names::Vector{Symbol}
    notes::Vector{String}   # lines for the log after its header (a restart)
end
RunState() = RunState(0.0, 0.0, 0.0, -Inf, -1, false, false, nothing, nothing, nothing, Symbol[], String[])

# what only the driver reads (run settings, output, monitors, schedules, checkpointing) is not a type parameter:
# changing it reuses the compiled driver loop
"""
    Simulation

A bound case: its region (mesh, fields, clock), the bound algorithm, the run settings, output,
monitors and the log. Built with `Simulation(model, config)`, which binds without running, and run
with `run!(sim)` or step by step with `start_run!`, `step!` and `finish!`. After the run:
`sim[:U]` (a field), `sim.log.p.initial_residual` (one entry per iteration), `sim.clock.time`,
`sim.status` (`:converged`, `:max_iterations`, `:stopped`, `:interrupted`, `:diverged`,
`:non_finite`) and `run_summary(sim)`.
"""
mutable struct Simulation{R<:Region,A<:Bound,TL<:TimeLevels,L<:RunLog,LS}
    region::R
    algorithm::A
    levels::TL
    runtime::Any
    output::Any
    monitors::Any
    log::L
    launch::LS # the LaunchSettings of its kernels, nothing for the defaults
    transient::Bool
    outer_loops::Int
    stop_when::Tuple
    status::Symbol
    progress::Bool
    directory::String
    state::RunState
    options::NamedTuple # keywords of the case for setup (petsc_options, forces)
    due::NamedTuple # the schedules of the run (output, report, checkpoint) as their next due point
    checkpoint::Any
    restart::Any # nothing, LatestCheckpoint() or a checkpoint directory: read when the first run starts
end

function Base.getproperty(sim::Simulation, s::Symbol)
    s === :clock && return getfield(sim, :region).clock
    getfield(sim, s)
end
Base.propertynames(::Simulation) = (fieldnames(Simulation)..., :clock)
# a field of the region, of a monitor (`U_mean`) or restart data
Base.getindex(sim::Simulation, name::Symbol) = _field(getfield(sim, :region), name)
function _field(r, name)
    f = lookup(r, name)
    isnothing(f) && throw(ArgumentError("the simulation has no field $name; it has $(join((keys(r.fields)..., first.(r.shared)...), ", "))"))
    f
end

Base.show(io::IO, sim::Simulation) = print(io, "Simulation(", nameof(typeof(sim.algorithm.params)),
    ", status=:", sim.status, ", step=", sim.clock.step, ", time=", sim.clock.time, ")")

"""
    Simulation(region, algorithm; runtime, options=(;), transient=false, outer_loops=1, output=nothing,
        monitors=nothing, launch=nothing, progress=false, directory=pwd(), checkpoint=nothing, restart=nothing,
        overwrite=false)

Binds `algorithm` on `region`: calls `setup(algorithm, state)`, where `state` holds the region, its
models (`state.model`), its numerics (`state.config`) and `options`, and logs the equations bound
with `region=` during it. `outer_loops` passes of the algorithm per step. `monitors`, a collection
of `AbstractMonitor`s, are then set up on the region (`setup(monitor, region)`) and kept with their
schedules. `checkpoint`, a `Checkpoint`, writes checkpoints; `restart` (`LatestCheckpoint()` or a
checkpoint directory) continues the run from one when it starts. With output on, a `directory` holding
the files of another run (`log.txt`, `case.json`) is an error unless the run restarts or `overwrite=true`.
"""
function Simulation(region::Region, algorithm::AbstractAlgorithm; runtime, options::NamedTuple=(;),
        transient::Bool=false, outer_loops::Integer=1, output=nothing, monitors=nothing, launch=nothing,
        progress::Bool=false, directory::AbstractString=pwd(), checkpoint=nothing, restart=nothing, overwrite::Bool=false)
    n = max_outer_loops(typeof(algorithm))
    outer_loops <= n || throw(ArgumentError(
        "$(nameof(typeof(algorithm))) takes at most outer_loops = $n (got $outer_loops)"))
    _check_support(typeof(algorithm), region, transient)
    transient && iszero(region.clock.dt) && (region.clock.dt = runtime.dt[1]) # a clock made without a step
    solver, log = _bind(region, algorithm, options, launch, transient, _mode(runtime))
    _check_overwrite(region, output, directory, restart, overwrite)
    output = _launched(() -> _open(output, region, directory), launch) # after setup: a refused case writes nothing
    c = region.clock
    due = (output=due_from(_every(output), c), report=due_from(_report_schedule(runtime), c),
        checkpoint=due_from(_every(checkpoint), c))
    monitors = _launched(() -> _bind_monitors(with_courant(monitors, solver.dt_control, output), region), launch)
    stops = _stops(runtime, transient)
    _watch!(monitors, stops)
    Simulation(region, solver, _launched(() -> time_levels(region, solver, transient), launch), runtime, output, monitors, log, launch, transient,
        Int(outer_loops), stops, :ready, progress, String(directory), RunState(), options, due,
        _checkpointing(checkpoint), _check_restart(region, checkpoint, restart))
end

# the stops of `Runtime(stop_when=...)`; by default a steady run stops when converged
_stops(runtime, transient) = _stops_of(hasproperty(runtime, :control) ? runtime.control : nothing, transient)
_stops_of(::Nothing, transient) = transient ? () : (Converged(),)
function _stops_of(control, transient)
    s = control.stop_when
    s === :default ? _stops_of(nothing, transient) : s === nothing ? () : s isa Tuple ? s : (s,)
end

# NEW SECTION. Support checked at bind

function _check_support(A, region, transient)
    hasproperty(region.numerics, :time) && _check_time_scheme(A, region.numerics.time, transient)
    nothing
end

function _check_writes(A, region)
    for n ∈ writes(A)
        haskey(region.fields, n) || throw(ArgumentError("$(nameof(A)) writes `$n`, which no part of the region " *
            "declares: give the part that owns it (the region has $(join(keys(region.fields), ", ")))"))
    end
end


function _check_time_scheme(A, s, transient)
    transient || s isa SteadyState || throw(ArgumentError(
        "$(nameof(typeof(s))) needs a transient run: a steady run has no time levels; use SteadyState"))
    supports(A, s) || throw(ArgumentError("$(nameof(A)) does not support the time scheme $(nameof(typeof(s))); use Euler"))
    nothing
end

function _check_slot(algorithm, model)
    s, A = slot(algorithm, model), typeof(algorithm)
    s ∈ slots(A) && return nothing
    isempty(slots(A)) && throw(ArgumentError("$(model_name(model)) is a region model, but $(nameof(A)) updates none"))
    throw(ArgumentError("$(model_name(model)) is updated at $(nameof(typeof(s)))(), which $(nameof(A)) does not " *
        "call: give At(slot, model) with one of " * join(("$(nameof(typeof(x)))()" for x ∈ slots(A)), ", ")))
end

# the run log holds the equations bound with `region=` during setup
function _bind(region, algorithm, options, launch, transient, mode)
    _check_writes(typeof(algorithm), region)
    state = (; region, model=region.models, config=region.numerics, options...)
    petsc = PETSC_OPTIONS => get(options, :petsc_options, "")
    parts = _launched(() -> with(() -> setup(algorithm, state), BINDING => region, petsc), launch)
    parts isa NamedTuple || throw(ArgumentError(
        "setup(::$(nameof(typeof(algorithm))), state) must return a NamedTuple, got $(typeof(parts))"))
    name_parts!(region, parts)
    foreach(m -> _check_slot(algorithm, m), region_models(region.models))
    models = _launched(() -> with(() -> map(m -> bind_model(m, region), region_models(region.models)), petsc), launch)
    warn_lagged_reads(algorithm, models)
    _check_petsc_keys(get(options, :petsc_options, ""), region)
    check_sources(region)
    solver = Bound(algorithm, (; parts..., models), region)
    foreach(((f, range),) -> predicted!(region, f, range), predicted(solver))
    dt_control = transient ? _launched(() -> time_step_control(solver, mode), launch) : nothing
    Bound(algorithm, (; getfield(solver, :parts)..., dt_control), region), RunLog{typeof(region.clock.time)}((region.equations...,))
end

# per-equation PETSc options name an equation of the region or one with its own solver settings (the wall distance)
_check_petsc_keys(o, region) = nothing
function _check_petsc_keys(o::NamedTuple, region)
    names = unique((:all, keys(region.numerics.solvers)..., (e.name for e ∈ region.equations if hasproperty(e, :name))...))
    bad = setdiff(keys(o), names)
    isempty(bad) || throw(ArgumentError("petsc_options: no equation named $(join(bad, ", ")); give one of $(join(names, ", "))"))
end

_launched(f, launch) = launch === nothing ? f() : with_launch(f, launch)
_launched(f, sim::Simulation) = _launched(f, sim.launch)

# NEW SECTION. Run settings

_iterations(sim) = sim.runtime.iterations
_mode(runtime) = hasproperty(runtime, :mode) ? runtime.mode : nothing
_control(sim) = sim.runtime.control
_report_schedule(runtime) = hasproperty(runtime, :control) ? runtime.control.report : Iterations(10)
_output_on(sim) = sim.output !== nothing
_mesh(sim) = mesh(sim.region)
_report_rank(sim) = is_report_rank(_mesh(sim))
_device_time(sim) = device_time(_get_backend(_mesh(sim)))


# NEW SECTION. The loop

"""
    run!(sim::Simulation)

Runs `sim` until a stop (iteration or time limit, convergence, `STOP` file, wall time, Ctrl-C, a
non-finite residual) and writes the final state. Calling it again continues the run.
"""
function run!(sim::Simulation)
    start_run!(sim)
    try
        while sim.status === :running
            step!(sim)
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
    start_run!(sim)

Starts a run: on the first run only, reads the checkpoint `restart` names, then computes what the
first iteration reads (`start!` of the algorithm), and puts the checkpoint's state back over it; a
later run continues from the state the last one left. Then opens the log files and holds Ctrl-C until
the end of each iteration. After fields are changed by hand between runs, `rebind!` makes the next run
start from them.
"""
function start_run!(sim::Simulation)
    sim.status === :running && throw(ArgumentError("start_run!: the run has started; call step! or finish!"))
    st = sim.state
    st.wall0 = _device_time(sim)
    st.last_write_step = -1
    st.interrupt = false
    sim.clock.taken = 0
    sim.checkpoint === nothing || (sim.checkpoint.last_wall = time())
    if sim.status === :ready
        s = _restart_source(sim)
        sim.restart = nothing # read once: a later start afresh (rebind!, update_geometry!) keeps its fields
        _launched(() -> start_up!(sim, _put_fields!(sim, s)), sim) # start! computes from the restored fields what the source lacks
        _resume!(sim, s)
        _write_case!(sim)
    end
    Base.exit_on_sigint(false)
    st.sigint = true
    _open_files!(sim)
    _start_series!(sim)
    sim.status = _limit_reached(sim) ? :max_iterations : :running
    sim
end

# what the first iteration reads: `given`, the fields the case or restart source gave (nothing: the whole state)
function start_up!(sim, given)
    exchange!(sim.region, cell_fields(sim.region))
    prepare_boundaries!(sim.region)
    foreach(start!, sim.algorithm.models)
    start!(sim.algorithm)
    isnothing(given) || start_derived!(sim.algorithm, given)
end

# a cell field set by hand on owned cells only reaches the ghosts before the first iteration reads them: one message
cell_fields(region) = Tuple(φ for φ ∈ values(region.fields) if φ isa Union{ScalarField,VectorField,TensorField,SymmetricTensorField})

# derived! of a model unless the case gave its derived fields; the algorithm's after a field made (start! made its own)
function start_derived!(solver, given)
    made = map(solver.models) do m
        d = derived_fields(m)
        !isempty(d) && all(∈(given), d) && return false
        derived!(m)
        !isempty(d)
    end
    any(made) && derived!(solver)
end
# the cell fields a model derives from its solved ones and predicts: what its derived! makes for the first iteration
derived_fields(m) = (s = fields(m.params); Tuple(n for n ∈ keys(s) if _derived(s[n])))
_derived(f::FieldSpec{F}) where F = !f.solved && f.predicted && f.output && F <: Union{ScalarField,VectorField}
_derived(f) = false

"""
    step!(sim; dt=nothing)

One time step (one outer iteration of a steady run): clock, the algorithm's passes, log, report,
monitors, stop checks and scheduled writes. `dt` replaces the time step of a transient run.
"""
function step!(sim::Simulation; dt=nothing)
    sim.status === :running || throw(ArgumentError("step!: the run is not running (status :$(sim.status))"))
    isnothing(dt) || !sets_time(sim.algorithm) || throw(ArgumentError(
        "step!: $(nameof(typeof(sim.algorithm.params))) sets its own time step; `dt` is not accepted"))
    solver = sim.algorithm
    clock = sim.clock
    t0 = _device_time(sim)
    _launched(sim) do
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
        finite = record!(sim.log, solver, clock.step)
        sim.state.step_wall = _device_time(sim) - t0
        _report!(sim)
        _update_monitors!(sim)
        flags = poll_stops(sim)
        finite && _write!(sim, flags) # a non-finite step is written to failed/ at finish
        finite && _checkpoint!(sim, flags)
        sim.status = _status(sim, flags, finite)
    end
    sim
end

# the passes of the algorithm, at each stage of the time scheme
function solve_step!(sim::Simulation)
    clock, solver = sim.clock, sim.algorithm
    for stage ∈ 1:n_stages(sim.levels.scheme)
        stage == 1 || next_stage!(sim.levels, clock, stage)
        for pass ∈ 1:sim.outer_loops
            clock.pass = pass
            isnothing(prepare_after(typeof(solver.params))) && prepare_boundaries!(sim.region)
            iterate!(solver)
        end
    end
end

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
then starts the step of the region's old levels (shift and predict, to tⁿ⁺ᵅᶠ under a midpoint scheme). Then
`begin_step!` of each model.
"""
function begin_step!(sim::Simulation; dt=nothing)
    c = sim.clock
    solver = sim.algorithm
    c.step += 1
    c.taken += 1
    c.pass = 1
    c.passes = sim.outer_loops
    c.land = _next_time(sim.due.output)
    sets_time(solver) || _advance_time!(sim, c, dt)
    # also when the algorithm sets the time (Godunov, Euler only: no predictor reads the Δt it sets later)
    sim.transient && start_step!(sim.levels, c)
    begin_boundaries_step!(region_boundaries(sim.region), c)
    foreach(begin_step!, solver.models)
    nothing
end

function _advance_time!(sim, c, dt)
    if sim.transient
        new_dt = something(dt, step_dt(sim.algorithm), c.dt)
        c.dt_prev = c.history == 0 ? new_dt : c.dt
        c.dt = new_dt
        c.time += new_dt
    else
        c.time = c.step
        c.dt = one(c.dt) # an iteration weighs one in time averages
    end
end

"""
    end_step!(sim)

After the last outer pass of a step: under a midpoint time scheme the levels advance to tⁿ⁺¹ (fields, rates and
constraints, and the clock); then the time step of the next step, from this step's Courant numbers.
"""
end_step!(sim::Simulation) = (sim.transient && end_step!(sim.levels, sim.clock); next_time_step!(sim.algorithm); nothing)

function _limit_reached(sim)
    c = sim.clock
    c.step >= _iterations(sim) && return true
    t_end = _control(sim).end_time
    t_end !== nothing && c.time >= t_end - 1e-6*max(abs(c.dt), eps(typeof(c.time)))
end

function _status(sim, flags, finite)
    finite || return :non_finite
    flags & STOP_INTERRUPT != 0 && return :interrupted
    flags & STOP_REQUESTED != 0 && return :stopped
    any(s -> s isa Diverged && diverged(sim.log, s), sim.stop_when) && return :diverged
    stops = filter(s -> !(s isa Diverged), sim.stop_when)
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
        _launched(sim) do
            _final_checkpoint!(sim)
            _finish_monitors!(sim)
            if _output_on(sim) && sim.clock.taken > 0
                if sim.status === :non_finite
                    _write_failed!(sim)
                elseif st.last_write_step != sim.clock.step
                    _write_now!(sim)
                end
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
        mask |= _wall_time_flag(sim, _control(sim).stop_at) | _wall_checkpoint_flag(sim.checkpoint)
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
# the time an adaptive step lands on: the next point of a time schedule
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
    writer::W # made when the simulation is bound
end
Output(; format=VTK(), fields=:default, every=nothing, directory="results") =
    Output(format, fields === :default ? fields : Tuple(fields), every, String(directory), nothing)

_every(o::Output) = o.every
_every(o) = nothing
_directory(o::Output) = o.directory
_directory(o) = "."

# the writer of the bound output, made in its directory (writers set up files there)
_open(o, region, case) = o
function _open(o::Output, region, case)
    w = cd(() -> initialise_writer(o.format, domain(region)), mkpath(joinpath(case, o.directory)))
    Output(o.format, o.fields, o.every, o.directory, w)
end

_marked(::Symbol, fields) = fields
_marked(names::Tuple, fields) = filter(f -> first(f) ∈ names, fields)

"""
    write_output!(output, sim)

Writes the fields of `sim` now, in the current directory. `nothing` writes nothing.
"""
write_output!(::Nothing, sim) = nothing
function write_output!(o::Output, sim)
    r = sim.region
    c = r.clock
    fields = _marked(o.fields, output_fields(sim.algorithm, r.output))
    write_results(c.step, output_time(sim), domain(r), o.writer, r.numerics.boundaries, ((String(n), f, field_units(r, f)) for (n, f) ∈ fields)...)
    _write_monitor_outputs(sim, o.writer)
end

# a WRITE request leaves the schedule as it is
function _write!(sim, flags)
    _output_on(sim) || return
    due = due!(sim.due.output, sim.clock)
    (due || flags & WRITE_REQUESTED != 0) && _write_now!(sim)
end

# the time the written files are named by; nothing names them by iteration
output_time(sim) = sim.transient ? sim.clock.time : nothing

function _write_now!(sim)
    t = _device_time(sim)
    cd(() -> write_output!(sim.output, sim), mkpath(joinpath(sim.directory, _directory(sim.output))))
    add_to_collection!(sim.output.writer, sim.clock.step, output_time(sim))
    sim.state.write_seconds = _device_time(sim) - t
    sim.state.last_write_step = sim.clock.step
end

function _write_failed!(sim)
    dir = mkpath(joinpath(sim.directory, "failed"))
    cd(() -> write_output!(sim.output, sim), dir)
end

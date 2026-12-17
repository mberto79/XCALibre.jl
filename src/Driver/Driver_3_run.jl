export Simulation, start_run!, step!, finish!, run_summary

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
    report_time::Float64    # last simulated time reported (TimeInterval)
end
RunState() = RunState(0.0, 0.0, 0.0, -Inf, -1, false, false, nothing, nothing, nothing, Symbol[], -Inf)

"""
    Simulation

A bound case: its region (mesh, fields, clock), the bound algorithm, the run settings, output,
monitors and the log. Built with `Simulation(model, config)`, which binds without running, and run
with `run!(sim)` or step by step with `start_run!`, `step!` and `finish!`. After the run:
`sim[:U]` (a field), `sim.log.p.initial_residual` (one entry per iteration), `sim.clock.time`,
`sim.status` (`:converged`, `:max_iterations`, `:stopped`, `:interrupted`, `:diverged`,
`:non_finite`) and `run_summary(sim)`.
"""
mutable struct Simulation{R<:Region,A<:Bound,TL<:TimeLevels,RT,O,M,L<:RunLog,H}
    region::R
    algorithm::A
    levels::TL
    runtime::RT
    output::O
    monitors::M
    log::L
    hardware::H
    transient::Bool
    outer_loops::Int
    stop_when::Tuple
    status::Symbol
    progress::Bool
    directory::String
    state::RunState
    options::NamedTuple # keywords of the case for setup (petsc_options, transpose_stress, forces)
end

function Base.getproperty(sim::Simulation, s::Symbol)
    s === :clock && return getfield(sim, :region).clock
    getfield(sim, s)
end
Base.propertynames(::Simulation) = (fieldnames(Simulation)..., :clock)
Base.getindex(sim::Simulation, name::Symbol) = _field(getfield(sim, :region).fields, name)
_field(fields, name) = haskey(fields, name) ? fields[name] : throw(ArgumentError(
    "the simulation has no field $name; it has $(join(keys(fields), ", "))"))

Base.show(io::IO, sim::Simulation) = print(io, "Simulation(", nameof(typeof(sim.algorithm.params)),
    ", status=:", sim.status, ", step=", sim.clock.step, ", time=", sim.clock.time, ")")

"""
    Simulation(region, algorithm; runtime, options=(;), transient=false, outer_loops=1, output=nothing,
        monitors=nothing, hardware=nothing, progress=false, directory=pwd())

Binds `algorithm` on `region`: calls `setup(algorithm, state)`, where `state` holds the region, its
models (`state.model`), its numerics (`state.config`) and `options`, and logs the equations bound
with `region=` during it. `outer_loops` passes of the algorithm per step.
"""
function Simulation(region::Region, algorithm::AbstractAlgorithm; runtime, options::NamedTuple=(;),
        transient::Bool=false, outer_loops::Integer=1, output=nothing, monitors=nothing, hardware=nothing,
        progress::Bool=false, directory::AbstractString=pwd())
    n = max_outer_loops(typeof(algorithm))
    outer_loops <= n || throw(ArgumentError(
        "$(nameof(typeof(algorithm))) takes at most outer_loops = $n (got $outer_loops)"))
    _check_support(typeof(algorithm), region, transient)
    transient && iszero(region.clock.dt) && (region.clock.dt = runtime.dt[1]) # a clock made without a step
    solver, log = _bind(region, algorithm, options, hardware)
    Simulation(region, solver, TimeLevels(region, transient), runtime, output, monitors, log, hardware, transient,
        Int(outer_loops), _stops(runtime, transient), :ready, progress, String(directory), RunState(), options)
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
    is_distributed_mesh(region.domain) && _check_distributed(A, region.models)
    hasproperty(region.numerics, :schemes) &&
        _check_time_schemes(A, _time_schemes(region.numerics.schemes), transient)
    nothing
end

function _check_distributed(A, models)
    gaps = (ifelse(distributed_ready(A), (), ("the $(nameof(A)) algorithm",))..., unready_models(A, models)...)
    isempty(gaps) || throw(ArgumentError("Not supported on a distributed mesh: $(join(gaps, ", ")). " *
        "Without its distributed linear-solve seam each rank would solve only its own block, and the result " *
        "would be wrong without any error. Run this case on a single process, or see the distributed section " *
        "of the documentation."))
end

# the explicit terms are taken at the time level of one scheme, shared by all fields
function _check_time_schemes(A, schemes, transient)
    for s ∈ schemes
        transient || s isa SteadyState || throw(ArgumentError(
            "$(nameof(typeof(s))) needs a transient run: a steady run has no time levels; use SteadyState"))
    end
    for s ∈ schemes
        supports(A, s) || throw(ArgumentError(
            "$(nameof(A)) does not support the time scheme $(nameof(typeof(s))); use Euler"))
    end
    kinds = unique(nameof(typeof(s)) for s ∈ schemes if !(s isa SteadyState))
    length(kinds) > 1 && throw(ArgumentError(
        "$(join(kinds, " and ")) cannot be combined: use the same time scheme for every field"))
    nothing
end

# the run log holds the equations bound with `region=` during setup
function _bind(region, algorithm, options, hardware)
    state = (; region, model=region.models, config=region.numerics, options...)
    parts = _launched(() -> setup(algorithm, state), hardware)
    parts isa NamedTuple || throw(ArgumentError(
        "setup(::$(nameof(typeof(algorithm))), state) must return a NamedTuple, got $(typeof(parts))"))
    Bound(algorithm, parts, region), RunLog{typeof(region.clock.time)}((region.equations...,))
end

_launched(f, hardware) = hardware === nothing ? f() : with_launch(f, hardware)
_launched(f, sim::Simulation) = _launched(f, sim.hardware)

# NEW SECTION. Run settings

_iterations(sim) = sim.runtime.iterations
_write_interval(sim) = sim.runtime.write_interval
_control(sim) = sim.runtime.control
_output_on(sim) = !signbit(_write_interval(sim))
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

Starts a run: computes what the first iteration reads (`start!` of the algorithm, on the first run
only; a later run continues from the state the last one left), opens the log files and holds Ctrl-C
until the end of each iteration. After fields are changed by hand between runs, `rebind!` makes the
next run start from them.
"""
function start_run!(sim::Simulation)
    sim.status === :running && throw(ArgumentError("start_run!: the run has started; call step! or finish!"))
    st = sim.state
    st.wall0 = _device_time(sim)
    st.last_write_step = -1
    st.interrupt = false
    sim.clock.taken = 0
    sim.status === :ready && _launched(sim) do
        start!(sim.algorithm)
    end
    Base.exit_on_sigint(false)
    st.sigint = true
    _open_files!(sim)
    sim.status = _limit_reached(sim) ? :max_iterations : :running
    sim
end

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
            begin_step!(sim; dt)
            for pass ∈ 1:sim.outer_loops
                clock.pass = pass
                iterate!(solver)
            end
            end_step!(sim)
        end
        finite = record!(sim.log, solver, clock.step)
        sim.state.step_wall = _device_time(sim) - t0
        _report!(sim)
        update_monitors!(sim.monitors, sim)
        flags = poll_stops(sim)
        finite && _write!(sim, flags) # a non-finite step is written to failed/ at finish
        sim.status = _status(sim, flags, finite)
    end
    sim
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
then starts the step of the region's old levels (`on_step_start!`, then shift and predict).
"""
function begin_step!(sim::Simulation; dt=nothing)
    c = sim.clock
    solver = sim.algorithm
    c.step += 1
    c.taken += 1
    c.pass = 1
    c.passes = sim.outer_loops
    sets_time(solver) && return nothing
    if sim.transient
        new_dt = something(dt, step_dt(solver), c.dt)
        c.dt_prev = c.history == 0 ? new_dt : c.dt
        c.dt = new_dt
        c.time += new_dt
        start_step!(sim.levels, c)
    else
        c.time = c.step
    end
    nothing
end

"""
    end_step!(sim)

After the last outer pass of a step. Does nothing with the time schemes of this release.
"""
end_step!(sim::Simulation) = nothing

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
    for s ∈ sim.stop_when
        s isa Converged && converged(sim.log) && return :converged
        s isa Diverged && diverged(sim.log, s) && return :diverged
    end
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
            if _output_on(sim) && sim.clock.taken > 0
                if sim.status === :non_finite
                    _write_failed!(sim)
                elseif st.last_write_step != sim.clock.step
                    _write_now!(sim)
                end
            end
        end
    finally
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
        mask |= _wall_time_flag(sim, _control(sim).stop_at)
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

# NEW SECTION. Output

"""
    write_output!(output, sim)

Writes the fields of `sim` now. `nothing` writes nothing.
"""
write_output!(::Nothing, sim) = nothing

"""
    update_monitors!(monitors, sim)

Updates the run-time post-processing at the end of a step.
"""
update_monitors!(::Nothing, sim) = nothing

function _write!(sim, flags)
    _output_on(sim) || return
    wi = _write_interval(sim)
    due = (wi > 0 && sim.clock.step % wi == 0) || flags & WRITE_REQUESTED != 0
    due && _write_now!(sim)
end

function _write_now!(sim)
    t = _device_time(sim)
    write_output!(sim.output, sim)
    sim.state.write_seconds = _device_time(sim) - t
    sim.state.last_write_step = sim.clock.step
end

function _write_failed!(sim)
    dir = mkpath(joinpath(sim.directory, "failed"))
    cd(() -> write_output!(sim.output, sim), dir)
end

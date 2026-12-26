# NEW SECTION: time-step limits and modes

# max_time_step(limit, model) is this rank's upper bound on dt (Inf for none), in every time-stepping mode, fixed dt included
abstract type TimeStepLimit end
contract(::Type{<:TimeStepLimit}) = (required=(max_time_step,), optional=())

# Mode (runtime.mode): update_dt!(ctrl, mode, model, iteration) sets, with set_time_step!, the dt of `iteration` from the
# Courant numbers of ctrl

# NEW SECTION: time-step control

# `dt`: the time step (the time increment under LocalTimeStepping, whose cell steps are in `courant.rate`)
mutable struct TimeStepControl{C<:CourantNumbers,L<:Tuple,A,TF<:Real,E}
    const courant::C
    const limits::L
    const mode::A
    const explicit::Bool
    const error::E # ErrorControl of a multi-stage scheme, or nothing
    dt::TF
end

# explicit: dt never held above the stability limit by min_shrink, LTS allowed; dt: the clock's step, so a rebound run continues it
function TimeStepControl(criteria::Tuple, model; mode=nothing, dt, limits::Tuple=(), explicit::Bool=false,
        scheme=nothing, rate=ScalarField(model.domain).values)
    _check_mode(mode, criteria, limits, explicit)
    TF = float_type(model.domain)
    ctrl = TimeStepControl(CourantNumbers(criteria, model.domain, rate, TF(dt)), limits, mode, explicit,
        error_control(mode, scheme, TF), TF(dt))
    _limit_dt!(ctrl, model)
    return ctrl
end

_check_mode(mode, criteria, limits, explicit) = nothing
function _check_mode(::LocalTimeStepping, criteria, limits, explicit)
    explicit || throw(ArgumentError("LocalTimeStepping is only supported by the explicit density-based solver"))
    length(criteria) == 1 && isempty(limits) ||
        throw(ArgumentError("LocalTimeStepping takes one Courant criterion and no time-step limits"))
    return nothing
end

# the step and the Courant numbers it was set from are carried to the next step
checkpoint_state(c::TimeStepControl) = (; c.dt, courant=checkpoint_state(c.courant),
    error=isnothing(c.error) ? nothing : checkpoint_state(c.error))
function restore_state!(c::TimeStepControl, data::NamedTuple)
    c.dt = data.dt
    restore_state!(c.courant, data.courant)
    isnothing(c.error) || isnothing(data.error) || restore_state!(c.error, data.error)
    nothing
end

time_step(ctrl::TimeStepControl) = ctrl.dt

# the step `dt` taken from the clock's time: an adaptive step lands on `target`; that of the controller stays, so the steps
# after it are not held back by max_grow
landed_step(::Adaptive, dt, clock, target) = landed(dt, clock.time, target)
landed_step(mode, dt, clock, target) = dt

# step of the explicit update: per cell under LocalTimeStepping, else that of the clock
cell_time_step(ctrl::TimeStepControl, clock) = _cell_time_step(ctrl.mode, ctrl, clock)
_cell_time_step(::LocalTimeStepping, ctrl, clock) = ctrl.courant.rate
_cell_time_step(mode, ctrl, clock) = clock.dt

# the Courant numbers at the current dt when something reads them, then the dt of `iteration` from the mode and the limits
function update_time_step!(ctrl::TimeStepControl, model, iteration::Integer)
    (ctrl.courant.read || !isnothing(ctrl.mode)) && update!(ctrl.courant, model, ctrl.dt)
    update_dt!(ctrl, ctrl.mode, model, iteration)
    _limit_dt!(ctrl, model)
    return ctrl
end

update_dt!(ctrl, ::Nothing, model, iteration) = nothing

function update_dt!(ctrl, a::Adaptive, model, iteration)
    isempty(ctrl.courant.criteria) && isnothing(ctrl.error) && return nothing # model limits only
    TF = typeof(ctrl.dt)
    factor = minimum(map((c, Co) -> TF(target_courant(c, a)) / (Co + eps(TF)), ctrl.courant.criteria, courant_numbers(ctrl.courant)); init=TF(a.max_grow))
    factor = min(factor, TF(max_error_step(ctrl.error, ctrl.dt)/ctrl.dt))
    shrink = ctrl.explicit ? zero(TF) : TF(a.min_shrink)
    set_time_step!(ctrl, ctrl.dt * clamp(factor, shrink, TF(a.max_grow)))
end

# cell steps cfl/λ, Courant number ramped from start_courant to max_courant
function update_dt!(ctrl, a::LocalTimeStepping, model, iteration)
    TF = typeof(ctrl.dt)
    frac = a.ramp > 0 ? min(one(TF), TF(iteration - 1) / TF(a.ramp)) : one(TF)
    cfl = TF(a.start_courant + (a.max_courant - a.start_courant) * frac)
    rate = ctrl.courant.rate
    @. rate = cfl / (rate + TF(1e-30))
    ctrl.dt = cfl / (ctrl.courant.max_rate[1] + TF(1e-30))
    return nothing
end

# the step of the clock and of the implicit Time terms;
# under LocalTimeStepping the turbulence step (min, mean or max of the cell steps)
terms_dt(ctrl, mesh) = _terms_dt(ctrl, ctrl.mode, mesh)
_terms_dt(ctrl, mode, mesh) = ctrl.dt
_terms_dt(ctrl, a::LocalTimeStepping, mesh) = typeof(ctrl.dt)(_reduce_dt(a.turbulence_dt, ctrl.courant.rate, ctrl.dt, mesh))

_reduce_dt(::MinDt, dt_cell, dt_min, mesh) = dt_min
_reduce_dt(::MaxDt, dt_cell, dt_min, mesh) = global_max(plain(maximum(owned(mesh, dt_cell); init=zero(eltype(dt_cell)))), mesh)
function _reduce_dt(::MeanDt, dt_cell, dt_min, mesh)
    dt = owned(mesh, dt_cell)
    sums = global_sum([plain(sum(dt)), length(dt)], mesh)
    return sums[1] / sums[2]
end

_limit_dt!(ctrl, model) = _limit_dt!(ctrl, ctrl.limits, model)
_limit_dt!(ctrl, ::Tuple{}, model) = nothing
function _limit_dt!(ctrl, limits::Tuple, model)
    dt_max = global_min(minimum(map(l -> plain(max_time_step(l, model)), limits)), model.domain)
    dt_max < ctrl.dt && set_time_step!(ctrl, typeof(ctrl.dt)(dt_max))
    return nothing
end

set_time_step!(ctrl, dt) = (ctrl.dt = dt; nothing)

# the first time step of `runtime` (or that of the restart it read)
host_dt(runtime, TF) = TF(runtime.dt[1])

# NEW SECTION: the control of a transient algorithm, built by the driver at bind

"""
    courant_criteria(solver)

The Courant criteria a transient algorithm holds its step to, on the bound algorithm (a criterion may
read its fields). Default `(ConvectiveCo(),)` with a flow, none without; `VOFPISO` adds `InterfaceCo`.
"""
courant_criteria(solver::Bound) = flow_criteria(hasproperty(solver.region.models, :flow) ? solver.region.models.flow : nothing)
flow_criteria(::Nothing) = ()
flow_criteria(flow) = (ConvectiveCo(),)

"""
    time_step_limits(solver)

The `TimeStepLimit`s of a transient algorithm itself (the film's capillary limit); a model limits the
step with `max_dt`. Default none.
"""
time_step_limits(solver::Bound) = ()

# explicit time integration: the step is never held above the stability limit, and LocalTimeStepping is allowed
explicit(::Type{<:AbstractAlgorithm}) = false

# the step limit of a model with a `max_dt` method
struct ModelLimit{M} <: TimeStepLimit
    model::M
end
max_time_step(l::ModelLimit, args...) = max_dt(l.model)

function time_step_control(s::Bound{<:AbstractAlgorithm}, mode)
    limits = (time_step_limits(s)..., map(ModelLimit, reduce((a, m) -> (a..., step_limits(m)...), s.models; init=()))...)
    A, rate = typeof(s.params), ScalarField(domain(s.region))
    mode isa LocalTimeStepping && restart_data!(s.region, :cell_dt, rate) # made at the end of a step for the next
    ctrl = TimeStepControl(courant_criteria(s), s.region.models; mode, limits, rate=rate.values, explicit=explicit(A), dt=s.region.clock.dt, scheme=time_scheme(s.region.numerics, true))
    s.region.cache[(CourantNumbers,)] = ctrl.courant # read by a Courant monitor
    ctrl
end

# the step after this one, the smallest the regions and components allow
function next_time_step!(sim::Simulation)
    foreach(r -> _launched(() -> next_time_step!(r.algorithm), r), sim.runs)
    share_time_step!(sim.runs, sim.components)
end
# a control without a Courant or error criterion does not grow its step, so only its limits count
_holds_step(c::TimeStepControl) = isnothing(c.mode) || !isempty(c.courant.criteria) || !isnothing(c.error)
function share_time_step!(runs, components=())
    limits = [Float64(max_dt(m)) for c ∈ components for m ∈ step_limits(c.model)]
    length(runs) == 1 && isempty(limits) && return nothing
    controls = [(r.algorithm.dt_control, r.region.models) for r ∈ runs if !isnothing(r.algorithm.dt_control)]
    isempty(controls) && return nothing
    held = [c.dt for (c, _) ∈ controls if _holds_step(c)]
    dt = minimum(isempty(held) ? [c.dt for (c, _) ∈ controls] : held)
    dt = oftype(dt, minimum(limits; init=Float64(dt)))
    for (c, model) ∈ controls
        set_time_step!(c, dt)
        _limit_dt!(c, model)
        dt = c.dt
    end
    foreach(((c, _),) -> set_time_step!(c, dt), controls)
end

# of one region, from its Courant numbers and the limits
next_time_step!(s::Bound) = _next_time_step!(s.dt_control, s)
_next_time_step!(::Nothing, s) = nothing
_next_time_step!(c::TimeStepControl, s) = update_time_step!(c, s.region.models, s.region.clock.step + 1)
# before the first step: an explicit one obeys its stability limit from the start; results hold no steps of the cells
function start_time_step!(sim::Simulation, afresh)
    foreach(r -> _launched(() -> _start_time_step!(r.algorithm.dt_control, r.algorithm, afresh), r), sim.runs)
    share_time_step!(sim.runs, sim.components)
end
_start_time_step!(::Nothing, s, afresh) = nothing
_start_time_step!(c::TimeStepControl, s, afresh) =
    c.explicit && (afresh || all(iszero, c.courant.max_rate)) ? _next_time_step!(c, s) : nothing

step_dt(s::Bound{<:AbstractAlgorithm}, target) = _step_dt(s.dt_control, s.region, target)
_step_dt(::Nothing, region, target) = nothing
_step_dt(c::TimeStepControl, region, target) = landed_step(c.mode, terms_dt(c, mesh(region)), region.clock, target)

# NEW SECTION: steady runs

# steady solvers read dt as an iteration counter; a time-stepping mode would be ignored
check_steady_runtime(model, runtime) = _check_steady_runtime(model.time, runtime, model.domain)
_check_steady_runtime(time, runtime, mesh) = nothing
function _check_steady_runtime(::Steady, runtime, mesh)
    isnothing(runtime.mode) || throw(ArgumentError(
        "$(nameof(typeof(runtime.mode))) needs a Transient() model; a steady run takes no `dt`"))
    dt = host_dt(runtime, Float64)
    isinteger(dt) || !is_report_rank(mesh) ||
        @warn "Steady run: `dt=$dt` is only an iteration counter; give none"
    return nothing
end

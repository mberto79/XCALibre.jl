export Clock, StepData

"""
    Clock(T=Float64; time=0, dt=0, step=0)

The time of a run, shared by its regions: `time`, `dt` and `dt_prev`; `step`, the time step or the outer iteration of a
steady run (it continues after a restart); `taken`, the steps taken in this run (0 before the first); `history`, the
valid old levels the driver keeps (a new run continues them). While a midpoint or multi-stage scheme solves, `time` is
that of its solve inside the step.
"""
mutable struct Clock{T<:Real}
    time::T
    dt::T
    dt_prev::T
    step::Int
    taken::Int
    history::Int
end
Clock(::Type{T}=Float64; time=zero(T), dt=zero(T), step=0) where T<:Real = Clock{T}(T(time), T(dt), T(dt), step, 0, 0)

"""
    StepData(clock::Clock)

The isbits copy of a `Clock` that kernels receive; `rdt` is `1/dt` (zero when `dt` is zero); `history`, the valid old
levels; `t_eval`, the time at which the time scheme solves. A new time or time step changes values only, so nothing
recompiles.
"""
struct StepData{T<:Real}
    time::T
    dt::T
    rdt::T
    dt_prev::T
    step::Int
    taken::Int
    history::Int
    t_eval::T
end
StepData(c::Clock{T}) where T = StepData{T}(c.time, c.dt,
    iszero(c.dt) ? zero(T) : one(T)/c.dt, c.dt_prev, c.step, c.taken, c.history, c.time)

# the step `dt` from `time` shortened to land on `target`: the rest of the way when `dt` reaches it, half of
# it when two steps would (no sliver step); a per-cell array of steps is kept
function landed(dt::Real, time, target)
    r = target - time
    r > 0 || return dt
    r <= dt*(1 + sqrt(eps(typeof(dt)))) ? oftype(dt, r) : r < 2dt ? oftype(dt, r/2) : dt
end
landed(dt::AbstractArray, time, target) = dt

# NEW SECTION: the step being solved

# the ends tⁿ and tⁿ⁺¹ of the step, whose solve is where the scheme puts the clock, and the time from the solve before to
# this one under a midpoint scheme
mutable struct StepWindow{T<:Real}
    start::T
    stop::T
    interval::T
end
StepWindow(c::Clock) = StepWindow(c.time, c.time, c.dt)

# the clock at tⁿ⁺¹ as the step opens; whether the step is cold: no old level is valid yet
function open_step!(w::StepWindow, c::Clock, s)
    cold = c.history == 0
    c.history = min(c.history + 1, history_levels(s))
    w.start, w.stop = c.time - c.dt, c.time
    cold
end
# the α_f of the step before: the first step of a run is backward Euler
last_fraction(s, c) = one(c.dt)
last_fraction(s::AlphaScheme, c) = c.history > 2 ? first_fraction(s, StepData(c)) : one(c.dt)
# the ratio of the line a step predicts on to the line it is drawn through, tⁿ⁻¹ to tⁿ or the last two solves
prediction_ratio!(w::StepWindow, c, s) = first_fraction(s, StepData(c))*Float64(c.dt)/Float64(c.dt_prev)
function prediction_ratio!(w::StepWindow, c, s::AlphaScheme)
    before = w.interval
    w.interval = c.history < 2 ? c.dt : (1 - last_fraction(s, c))*c.dt_prev + first_fraction(s, StepData(c))*c.dt
    c.history < 2 ? one(before) : w.interval/before
end
# the clock at the time of the solve of `stage`
evaluate_at!(w::StepWindow, c::Clock, s, stage=1) =
    (c.time = w.stop - (1 - solve_fraction(s, StepData(c), stage))*c.dt; nothing)
solve_fraction(s, step, stage) = first_fraction(s, step)
solve_fraction(s::MultistageScheme, step, stage) = oftype(step.dt, stage_tableau(s, step).c[stage])
# the step again with the smaller `dt`
reopen_step!(w::StepWindow, c::Clock, dt) = (c.dt = dt; c.time = w.stop = w.start + dt; nothing)
close_step!(w::StepWindow, c::Clock, s) = nothing
close_step!(w::StepWindow, c::Clock, ::AlphaScheme) = (c.time = w.stop; nothing)

export Clock, StepData, with_clock, run_clock

"""
    Clock(T=Float64; time=0, dt=0, step=0)

Host-side owner of the step data of a run: `time`, `dt` and `dt_prev`; `step`, the time step
or the outer iteration of a steady run (it continues after a restart); `taken`, the steps taken
in this run (0 before the first); `pass`, the outer pass within the step.
"""
mutable struct Clock{T<:Real}
    time::T
    dt::T
    dt_prev::T
    step::Int
    taken::Int
    pass::Int
end
Clock(::Type{T}=Float64; time=zero(T), dt=zero(T), step=0) where T<:Real =
    Clock{T}(T(time), T(dt), T(dt), step, 0, 1)

"""
    StepData(clock::Clock)

The isbits copy of a `Clock` that kernels receive; `rdt` is `1/dt` (zero when `dt` is zero).
A new time or time step changes values only, so nothing recompiles.
"""
struct StepData{T<:Real}
    time::T
    dt::T
    rdt::T
    dt_prev::T
    step::Int
    taken::Int
end
StepData(c::Clock{T}) where T = StepData{T}(c.time, c.dt,
    iszero(c.dt) ? zero(T) : one(T)/c.dt, c.dt_prev, c.step, c.taken)

# the clock of the solver call in progress: bound objects made during it share it
const RUN_CLOCK = ScopedValues.ScopedValue{Union{Nothing,Clock}}(nothing)

"""
    with_clock(f, T::Type{<:Real})

Runs `f()` with a new `Clock{T}` as the run clock: objects bound during `f` (gradients) refer to it
and the solver loop sets its time.
"""
with_clock(f::F, ::Type{T}) where {F,T<:Real} = ScopedValues.with(f, RUN_CLOCK => Clock(T))

"""
    run_clock(T::Type{<:Real})

The run clock set by `with_clock`, or a new `Clock{T}` at time zero outside a run.
"""
run_clock(::Type{T}) where T<:Real = (c = RUN_CLOCK[]; c === nothing ? Clock(T) : c)

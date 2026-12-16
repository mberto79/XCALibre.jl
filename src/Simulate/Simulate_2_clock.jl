export Clock, StepData, written!

"""
    Clock(T=Float64; time=0, dt=0, step=0)

Host-side owner of the step data of a run: `time`, `dt` and `dt_prev`; `step`, the time step
or the outer iteration of a steady run (it continues after a restart); `taken`, the steps taken
in this run (0 before the first); `pass`, the outer pass within the step, of `passes`; `writes`, the
write count of each field marked `written!`, by which bound gradients know they are current.
"""
mutable struct Clock{T<:Real}
    time::T
    dt::T
    dt_prev::T
    step::Int
    taken::Int
    pass::Int
    passes::Int
    writes::IdDict{Any,Int}
end
Clock(::Type{T}=Float64; time=zero(T), dt=zero(T), step=0) where T<:Real =
    Clock{T}(T(time), T(dt), T(dt), step, 0, 1, 1, IdDict{Any,Int}())

"""
    written!(clock, φ)

Marks the field `φ` as written: its bound gradients on `clock` are no longer current. `solve!`,
`relax!` and the pressure correction mark their unknowns; code that writes a field directly marks
it before a gradient of it is refreshed with `current!`.
"""
written!(c::Clock, φ) = (c.writes[φ] = write_count(c, φ) + 1; nothing)
write_count(c::Clock, φ) = get(c.writes, φ, 0)

"""
    StepData(clock::Clock)

The isbits copy of a `Clock` that kernels receive; `rdt` is `1/dt` (zero when `dt` is zero);
`t_eval`, the time at which the time scheme solves (tⁿ⁺¹ for every scheme of this release).
A new time or time step changes values only, so nothing recompiles.
"""
struct StepData{T<:Real}
    time::T
    dt::T
    rdt::T
    dt_prev::T
    step::Int
    taken::Int
    t_eval::T
end
StepData(c::Clock{T}) where T = StepData{T}(c.time, c.dt,
    iszero(c.dt) ? zero(T) : one(T)/c.dt, c.dt_prev, c.step, c.taken, c.time)

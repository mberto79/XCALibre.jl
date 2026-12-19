export WallTime, Converged, Below, Diverged, AbstractSchedule, AtIteration, AtTime, Iterations, TimeInterval

"""
    WallTime(; hours=0, minutes=0, seconds=0)

A wall-clock time. `Runtime(stop_at=WallTime(hours=23.5))` ends a run cleanly before a job limit,
keeping back the time the last write took.
"""
struct WallTime
    seconds::Float64
end
WallTime(; hours=0, minutes=0, seconds=0) = WallTime(3600hours + 60minutes + seconds)

"""
    Converged()
    Converged(monitor, column; window, rtol)

`Runtime(stop_when=Converged())`: the run stops when the residual of every solved equation is at or
below the `convergence` of its solver settings. The default of steady runs.

`Converged(monitor, column; window, rtol)`: a monitored value has settled: over the last `window` entries of
`column` in the series of the monitor named `monitor` (its file name, e.g. `:coefficients_cylinder`), the
spread `max - min` is at most `rtol` times the magnitude of their mean. A value that settles at a large
error passes this test: see [`Below`](@ref). In a tuple, the run stops when every `Converged` and `Below` is met.
"""
struct Converged{N}
    monitor::N # nothing: the residuals
    column::Symbol
    window::Int
    rtol::Float64
end
Converged() = Converged(nothing, :residuals, 0, 0.0)
function Converged(monitor, column; window::Integer, rtol::Real)
    window >= 1 || throw(ArgumentError("Converged: window must be at least 1, got $window"))
    Converged(Symbol(monitor), Symbol(column), Int(window), Float64(rtol))
end

"""
    Below(monitor, column; tol)

`Runtime(stop_when=Below(...))`: the run stops when the magnitude of the latest entry of `column` in the
series of the monitor named `monitor` is below `tol` (an imbalance small enough). In a tuple, the run stops
when every `Converged` and `Below` is met.
"""
struct Below
    monitor::Symbol
    column::Symbol
    tol::Float64
end
Below(monitor, column; tol::Real) = Below(Symbol(monitor), Symbol(column), Float64(tol))

"""
    Diverged(; growth=1e3, window=50)

`Runtime(stop_when=Diverged(...))`: the run stops with status `:diverged` when a residual grew by
`growth` over the last `window` iterations. Opt-in; without it a diverging run ends as
`:non_finite` or `:max_iterations`.
"""
struct Diverged
    growth::Float64
    window::Int
end
Diverged(; growth=1e3, window=50) = Diverged(growth, window)

"""
    AbstractSchedule

Supertype of schedules, kept by the driver as the next iteration or time they are due. Points:
`AtIteration(n)`, `AtTime(t)`; periods: `Iterations(n)`, `TimeInterval(t)`.
"""
abstract type AbstractSchedule end

"""
    AtIteration(n)

A schedule: once, at iteration `n` (time step `n` in a transient run).
"""
struct AtIteration <: AbstractSchedule
    n::Int
end

"""
    AtTime(t)

A schedule: once, at simulated time `t`.
"""
struct AtTime{T<:Real} <: AbstractSchedule
    t::T
end
AtTime(t::Number) = AtTime(to_si(t, SI.time, "AtTime"))

"""
    Iterations(n)

A schedule: every `n` iterations (time steps in a transient run), counted from iteration 0 (from
a monitor's `start`).
"""
struct Iterations <: AbstractSchedule
    n::Int
    Iterations(n::Integer) = n >= 1 ? new(n) : throw(ArgumentError("Iterations(n) needs n >= 1, got $n"))
end

"""
    TimeInterval(t)

A schedule: every `t` of simulated time, counted from time 0 (from a monitor's `start`).
"""
struct TimeInterval{T<:Real} <: AbstractSchedule
    t::T
    TimeInterval(t::T) where T<:Real = t > 0 ? new{T}(t) : throw(ArgumentError("TimeInterval(t) needs t > 0, got $t"))
end
TimeInterval(t::Number) = TimeInterval(to_si(t, SI.time, "TimeInterval"))

# driver settings carried by Runtime until Simulation takes them as keywords
struct RunControl{E,S,W,R}
    outer_loops::Int
    end_time::E
    stop_at::S
    stop_when::W
    report::R
end

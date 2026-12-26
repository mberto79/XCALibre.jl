export AbstractSchedule, AtIteration, AtTime, Iterations, TimeInterval

# NEW SECTION: schedules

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
struct AtTime{T} <: AbstractSchedule
    t::T
end
units(::Type{<:AtTime}) = (t=SI.time,)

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
struct TimeInterval{T} <: AbstractSchedule
    t::T
    TimeInterval(t::T) where T = t > zero(t) ? new{T}(t) : throw(ArgumentError("TimeInterval(t) needs t > 0, got $t"))
end
units(::Type{<:TimeInterval}) = (t=SI.time,)

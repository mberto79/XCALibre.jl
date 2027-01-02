export WallTime, Converged, Diverged, Iterations, TimeInterval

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

`Runtime(stop_when=Converged())`: the run stops when the residual of every solved equation is at or
below the `convergence` of its solver settings. The default of steady runs.
"""
struct Converged end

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
    Iterations(n)

A schedule: every `n` iterations (time steps in a transient run).
"""
struct Iterations
    n::Int
end

"""
    TimeInterval(t)

A schedule: every `t` of simulated time.
"""
struct TimeInterval{T<:Real}
    t::T
end

# driver settings carried by Runtime until Simulation takes them as keywords
struct RunControl{E,S,W,R}
    outer_loops::Int
    end_time::E
    stop_at::S
    stop_when::W
    report::R
end

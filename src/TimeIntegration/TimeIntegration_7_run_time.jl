export Steady, Transient, Adaptive, LocalTimeStepping, WallTime, Converged, Settled, Below, Diverged

# NEW SECTION: the step of a run

# what sets the step of a run whose step is not a number; `first_step(mode)`: its first one (default: field `initial`)
abstract type AbstractTimeStepping end
first_step(mode::AbstractTimeStepping) = first_step(mode.initial)
first_step(dt::Number) = float(dt)
first_step(dt::InSI) = dt

"""
    Adaptive(; initial, max_courant=0.75, min_shrink=0.1, max_grow=1.2, tolerance=Inf)

A time step that follows the Courant number, from `initial`: each step aims at `max_courant` (and at the limits of the
algorithm's own, such as `max_interface_courant` of `VOFPISO`), changing by a factor between `min_shrink` and `max_grow`.
`min_shrink` is not applied by an explicit scheme, whose step never exceeds its stability limit.

`tolerance`, with a multi-stage time scheme (`TRBDF2()`, `ESDIRK3()`, `ESDIRK4()`), also holds the estimated error of a step:
for each unknown with a time derivative its root mean square over that of the unknown, the largest of them. A step above the
tolerance is taken again with a smaller Δt. `max_courant=Inf` leaves the step to the error alone. The linear solves need
tolerances well below it.
"""
struct Adaptive{T,F<:Real} <: AbstractTimeStepping
    initial::T
    max_courant::F
    min_shrink::F
    max_grow::F
    tolerance::F
end
function Adaptive(; initial, max_courant=0.75, min_shrink=0.1, max_grow=1.2, tolerance=Inf, kwargs...)
    haskey(kwargs, :max_alpha_courant) && throw(Removed08("Adaptive(max_alpha_courant=...)",
        "give `VOFPISO(max_interface_courant=...)`: the interface belongs to that algorithm"))
    isempty(kwargs) || throw(ArgumentError("Adaptive has no keyword $(join(keys(kwargs), ", "))"))
    initial isa Real && _positive("Adaptive", "initial", initial)
    foreach((n, x) -> _positive("Adaptive", n, x), ("max_courant", "min_shrink", "tolerance"), (max_courant, min_shrink, tolerance))
    min_shrink <= 1 <= max_grow || throw(ArgumentError("Adaptive: `min_shrink` is at most 1 and `max_grow` at least 1, got $min_shrink and $max_grow"))
    Adaptive(float(initial), promote(max_courant, min_shrink, max_grow, tolerance)...)
end
_positive(what, name, x) = x > 0 || throw(ArgumentError("$what: `$name` must be positive, got $x"))
units(::Type{<:Adaptive}) = (initial=SI.time,)

# how the implicit equations beside an explicit one reduce the cell steps to one; types, so the mode is isbits
struct MinDt end
struct MeanDt end
struct MaxDt end

"""
    LocalTimeStepping(integrator=RK5(); max_courant=1.0, start_courant=max_courant, ramp=0, turbulence_dt=:min)

Marches a steady case in pseudo-time, each cell with a step of its own:
`dt_i = Co / (0.5 Σ_f (|U_i·n_f| + a_i) A_f / V_i + ν_eff Σ_f A_f² / V_i²)`, so the converged solution does not depend on the
steps and the iterations are no time history. An option of the algorithm, `Godunov(pseudo_time=LocalTimeStepping(...))`.

- `integrator`: the explicit integration of an iteration, `FEuler()`, `RK2()`, `SSPRK3()`, `RK3()`, `RK4()` or `RK5()`.
- `max_courant`: the Courant number of every cell, reached linearly from `start_courant` over `ramp` iterations.
- `turbulence_dt`: the turbulence equations take one step, the `:min`, `:mean` or `:max` of those of the cells.
"""
struct LocalTimeStepping{I<:AbstractIntegrator,F<:Real,R<:Union{MinDt,MeanDt,MaxDt}} <: AbstractTimeStepping
    integrator::I
    max_courant::F
    start_courant::F
    ramp::Int
    turbulence_dt::R
end
function LocalTimeStepping(integrator::AbstractIntegrator=RK5(); max_courant=1.0, start_courant=max_courant, ramp=0, turbulence_dt=:min, kwargs...)
    for (old, new) in (:maxCo => :max_courant, :startCo => :start_courant)
        haskey(kwargs, old) && throw(Removed08("LocalTimeStepping($old=...)", "give `$new=...`, named as in `Adaptive`"))
    end
    isempty(kwargs) || throw(ArgumentError("LocalTimeStepping has no keyword $(join(keys(kwargs), ", "))"))
    foreach((n, x) -> _positive("LocalTimeStepping", n, x), ("max_courant", "start_courant"), (max_courant, start_courant))
    ramp >= 0 || throw(ArgumentError("LocalTimeStepping: `ramp` must not be negative, got $ramp"))
    LocalTimeStepping(integrator, promote(float(max_courant), float(start_courant))..., Int(ramp), _reduction(turbulence_dt))
end
_reduction(s::Symbol) = s === :min ? MinDt() : s === :mean ? MeanDt() : s === :max ? MaxDt() :
    throw(ArgumentError("`turbulence_dt` must be :min, :mean or :max, got :$s"))
first_step(::LocalTimeStepping) = 1.0 # every iteration sets the steps of the cells before they are used

# NEW SECTION: the end of a run

"""
    WallTime(; hours=0, minutes=0, seconds=0)

A wall-clock time. `Simulation(...; stop_at=WallTime(hours=23.5))` ends a run cleanly before a job limit,
keeping back the time the last write took.
"""
struct WallTime
    seconds::Float64
end
WallTime(; hours=0, minutes=0, seconds=0) = WallTime(3600hours + 60minutes + seconds)

"""
    Converged(tolerance=1e-7; residuals...)

Stops a run (`stop_when=`) when the residual of every solved equation is at or below `tolerance`, or below its own:
`Converged(1e-7; p=1e-5)`. The residual, `Σ|b - Ax| / Σ|Aᵢᵢxᵢ|`, is taken on the field before its solve, so it does not depend on
the settings of the linear solver. The default of a steady run.
"""
struct Converged{N<:NamedTuple}
    tolerance::Float64
    residuals::N
end
Converged(tolerance::Real=1e-7; residuals...) = Converged(Float64(tolerance), map(Float64, NamedTuple(residuals)))
tolerance(c::Converged, name) = get(c.residuals, name, c.tolerance)

"""
    Settled(monitor, column; window, rtol)

Stops a run (`stop_when=`) when a monitored value has settled: over the last `window` entries of `column` in the series of the
monitor named `monitor` (its file name, e.g. `:coefficients_cylinder`), the spread `max - min` is at most `rtol` times the
magnitude of their mean. A value that settles at a large error passes this test: see [`Below`](@ref).
"""
struct Settled
    monitor::Symbol
    column::Symbol
    window::Int
    rtol::Float64
end
function Settled(monitor, column; window::Integer, rtol::Real)
    window >= 1 || throw(ArgumentError("Settled: window must be at least 1, got $window"))
    Settled(Symbol(monitor), Symbol(column), Int(window), Float64(rtol))
end

"""
    Below(monitor, column; tol)

Stops a run (`stop_when=`) when the magnitude of the latest entry of `column` in the series of the monitor named `monitor` is
below `tol` (an imbalance small enough).
"""
struct Below
    monitor::Symbol
    column::Symbol
    tol::Float64
end
Below(monitor, column; tol::Real) = Below(Symbol(monitor), Symbol(column), Float64(tol))

"""
    Diverged(; growth=1e3, window=50)

Stops a run (`stop_when=`) with status `:diverged` when a residual grew by `growth` over the last `window` iterations. Opt-in;
without it a diverging run ends as `:non_finite` or `:max_iterations`.
"""
struct Diverged
    growth::Float64
    window::Int
end
Diverged(; growth=1e3, window=50) = Diverged(growth, window)

const StopCriterion = Union{Converged,Settled,Below,Diverged}
_stops(::Nothing) = ()
_stops(s::StopCriterion) = (s,)
_stops(s::Tuple{Vararg{StopCriterion}}) = s
_stops(s) = throw(ArgumentError("`stop_when` takes Converged(...), Settled(monitor, column; ...), Below(monitor, column; tol), " *
    "Diverged(...), a tuple of them or `nothing`, got $s"))

# NEW SECTION: how a run advances

# the `time` of a `Simulation`
abstract type AbstractRunTime end

"""
    Steady(; iterations, stop_when=Converged(1e-7))

The `time` of a steady `Simulation`: at most `iterations` iterations, ended before by `stop_when`: `Converged(tolerance)`,
`Settled(monitor, column; window, rtol)`, `Below(monitor, column; tol)`, `Diverged(; growth, window)`, a tuple of them (stops when
all but `Diverged` are met, or `Diverged` is) or `nothing`.
"""
struct Steady{S<:Tuple} <: AbstractRunTime
    iterations::Int
    stop_when::S
end
function Steady(; iterations=nothing, stop_when=Converged(), kwargs...)
    isempty(kwargs) || throw(ArgumentError("a steady run takes `iterations` and `stop_when`, not $(join(keys(kwargs), ", "))"))
    isnothing(iterations) && throw(ArgumentError("give the iterations of the steady run, `Steady(iterations=n)`, as " *
        "`Simulation(model, config; time=Steady(iterations=n))`"))
    iterations >= 0 || throw(ArgumentError("Steady: `iterations` must not be negative, got $iterations"))
    Steady(Int(iterations), _stops(stop_when))
end

"""
    Transient(scheme=Euler(); dt, end_time=nothing, iterations=nothing, outer_loops=1, stop_when=nothing)

The `time` of a transient `Simulation`, to `end_time` or for `iterations` time steps, whichever comes first.

- `scheme`: the time scheme of every equation: `Euler()`, `CrankNicolson()`, `GeneralizedAlpha(ρ∞)`, `BDF2()`, `TRBDF2()`, `ESDIRK3()`
  or `ESDIRK4()`; with `Godunov` also the explicit `FEuler()`, `RK2()` and `SSPRK3()`.
- `dt`: the time step, a number or `Adaptive(initial=..., max_courant=...)`.
- `outer_loops`: the passes of the algorithm in a time step, with the old levels unchanged.
- `stop_when`: what else ends the run, as in [`Steady`](@ref).

```julia
time = Transient(dt=1e-3, iterations=1000)
time = Transient(BDF2(); dt=Adaptive(initial=1e-4, max_courant=0.75), end_time=0.5)
```
"""
struct Transient{S<:Union{TimeScheme,AbstractIntegrator},D,E,W<:Tuple} <: AbstractRunTime
    scheme::S
    dt::D
    end_time::E
    iterations::Int
    outer_loops::Int
    stop_when::W
end
function Transient(scheme::Union{TimeScheme,AbstractIntegrator}=Euler(); dt=nothing, end_time=nothing, iterations=nothing, outer_loops=1, stop_when=nothing)
    isnothing(dt) && throw(ArgumentError("give the time step of the transient run, `Transient(scheme; dt, end_time)`, as " *
        "`Simulation(model, config; time=Transient(...))`"))
    scheme isa SteadyState && throw(ArgumentError("a transient run takes a time scheme, not SteadyState(): give `time=Steady(iterations=n)`"))
    dt isa LocalTimeStepping && throw(ArgumentError("cells with steps of their own share no time: LocalTimeStepping is of a steady " *
        "run, `time=Steady(iterations=n)` with `algorithm=Godunov(pseudo_time=LocalTimeStepping(...))`"))
    isnothing(end_time) && isnothing(iterations) && throw(ArgumentError("give `end_time` or `iterations` to the transient run"))
    dt isa Real && _positive("Transient", "dt", dt)
    something(iterations, 0) >= 0 || throw(ArgumentError("Transient: `iterations` must not be negative, got $iterations"))
    outer_loops >= 1 || throw(ArgumentError("`outer_loops` must be at least 1, got $outer_loops"))
    Transient(scheme, dt, end_time, Int(something(iterations, typemax(Int))), Int(outer_loops), _stops(stop_when))
end
units(::Type{<:Transient}) = (dt=SI.time, end_time=SI.time)

outer_loops(::Steady) = 1
outer_loops(t::Transient) = t.outer_loops
end_time(::Steady) = nothing
end_time(t::Transient) = t.end_time
first_step(::Steady) = 1.0 # an iteration
first_step(t::Transient) = first_step(t.dt)

# the time scheme of a region and what sets its step beside a number; a steady algorithm may march in pseudo-time
marching(t::Transient, pseudo_time) = t.scheme, t.dt isa AbstractTimeStepping ? t.dt : nothing
marching(::Steady, ::Nothing) = SteadyState(), nothing
marching(::Steady, mode::LocalTimeStepping) = mode.integrator, mode

# the scheme of the implicit equations of a run: beside an explicit integration they step with Euler
implicit_scheme(s::TimeScheme) = s
implicit_scheme(::AbstractIntegrator) = Euler()
# a multistage scheme for steady problems is no time history
time_accurate(::Any) = true
time_accurate(::RKJST) = false

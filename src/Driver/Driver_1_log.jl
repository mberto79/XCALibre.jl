export RunLog, LogSeries

"""
    LogSeries

The log of one solved quantity (`p`, `Ux`, `k`): per iteration, `step`, `initial_residual` (the
value reported and tested for convergence), `final_residual` (after the solve, `NaN` for a residual
an algorithm reports without a linear solve) and `iterations` (linear-solver iterations of all its
solves); the initial residual is that of the iteration's first solve, the final one that of its last; `solves`, every solve as `(step, SolveStats)`.
"""
struct LogSeries{F<:Real}
    step::Vector{Int}
    initial_residual::Vector{F}
    final_residual::Vector{F}
    iterations::Vector{Int}
    solves::Vector{Tuple{Int,SolveStats{F}}}
end
LogSeries{F}() where F = LogSeries{F}(Int[], F[], F[], Int[], Tuple{Int,SolveStats{F}}[])

"""
    RunLog

The log of a region, `sim.log` (of several, `sim.log.fluid`): one `LogSeries` per solved quantity, read as
`sim.log.p`, `sim.log.Ux`; `names`, in the order first logged. The region's own name, `sim.log.main`, is the log itself.
"""
mutable struct RunLog{F<:Real,E}
    const region::Symbol
    equations::E
    series::Dict{Symbol,LogSeries{F}}
    names::Vector{Symbol}
    non_finite::Union{Nothing,NamedTuple}
    seconds::Float64 # host time in solve! of all equations
end
RunLog{F}(region, equations) where F =
    RunLog{F,typeof(equations)}(region, equations, Dict{Symbol,LogSeries{F}}(), Symbol[], nothing, 0.0)
# the record of `log` kept for the rebuilt `equations`
RunLog(log::RunLog{F}, equations) where F =
    RunLog{F,typeof(equations)}(getfield(log, :region), equations, getfield(log, :series), getfield(log, :names), log.non_finite, log.seconds)

function Base.getproperty(l::RunLog, s::Symbol)
    s ∈ fieldnames(RunLog) && return getfield(l, s)
    series = getfield(l, :series)
    haskey(series, s) || s === getfield(l, :region) && return l
    haskey(series, s) || throw(ArgumentError("the log has no entry $s; it has $(join(getfield(l, :names), ", "))"))
    series[s]
end
Base.propertynames(l::RunLog) = (getfield(l, :names)...,)
Base.haskey(l::RunLog, s::Symbol) = haskey(getfield(l, :series), s)

function _series!(log::RunLog{F}, name::Symbol) where F
    get!(getfield(log, :series), name) do
        push!(getfield(log, :names), name)
        LogSeries{F}()
    end
end

_component_names(name, φ, stats) = length(stats) == 1 ? (name,) : map(c -> Symbol(name, c), (:x, :y, :z))[1:length(stats)]
_component_names(name, W::StateField, stats) = keys(W.fields)

# moves the solves of this iteration from the equations into the log; returns false on a non-finite residual
function record!(log::RunLog, solver, step::Int)
    finite = _record_equations!(log, step, log.equations...)
    mapfoldl(part -> _record_residuals!(log, part, step), &, (solver, solver.models...)) && finite
end

_record_equations!(log, step) = true
function _record_equations!(log, step, e, rest...)
    ok = _record_equation!(log, step, e)
    _record_equations!(log, step, rest...) && ok
end

function _record_equation!(log::RunLog{F}, step, e) where F
    history = e.state.history
    isempty(history) && return true
    names = _component_names(e.name, e.unknown, first(history))
    log.seconds += sum(stats -> first(stats).seconds, history)
    ok = true
    for (k, name) ∈ enumerate(names)
        s = _series!(log, name)
        its = 0
        for stats ∈ history
            st = stats[k]
            push!(s.solves, (step, st))
            its += st.iterations
            if ok && !isfinite(st.initial_residual)
                ok = false
                _non_finite!(log, step, name, e.unknown)
            end
        end
        # the first solve's initial residual is the iteration's, the last's final
        push!(s.step, step); push!(s.initial_residual, history[1][k].initial_residual)
        push!(s.final_residual, history[end][k].final_residual); push!(s.iterations, its)
    end
    empty!(history)
    ok
end

function _record_residuals!(log::RunLog{F}, part, step) where F
    ok = true
    for (name, v) ∈ pairs(residuals(part))
        s = _series!(log, name)
        push!(s.step, step); push!(s.initial_residual, F(v)); push!(s.final_residual, F(NaN)); push!(s.iterations, 0)
        if ok && !isfinite(v)
            ok = false
            _non_finite!(log, step, name, nothing)
        end
    end
    ok
end

function _non_finite!(log::RunLog, step, name, field)
    log.non_finite === nothing || return
    lo, hi = _extrema(field)
    log.non_finite = (; step, name, min=lo, max=hi)
end
_extrema(::Nothing) = (NaN, NaN)
_extrema(f) = (vals = _values(f); isempty(vals) ? (NaN, NaN) : (minimum(vals), maximum(vals)))
_values(f::AbstractScalarField) = f.values
_values(W::StateField) = mapreduce(Array, vcat, arrays(W))
_values(f::AbstractVectorField) = vcat(Array(f.x.values), Array(f.y.values), Array(f.z.values))

# the latest reported residual of each quantity
latest(log::RunLog) = (; (n => log.series[n].initial_residual[end] for n ∈ log.names)...)

function converged(log::RunLog, c::Converged)
    isempty(log.names) && return false
    all(n -> log.series[n].initial_residual[end] <= tolerance(c, haskey(c.residuals, n) ? n : _logged_name(log, n)), log.names)
end
# the equation of a logged component: `U` of `Ux`, `W` of `rhoE`
function _logged_name(log, name)
    i = findfirst(e -> e isa Equation && name ∈ _component_names(e.name, e.unknown, e.stats), log.equations)
    isnothing(i) ? name : log.equations[i].name
end

function diverged(log::RunLog, d)
    any(log.names) do n
        r = log.series[n].initial_residual
        length(r) > d.window && r[end] >= d.growth*r[end-d.window] > 0 # nothing grows from zero
    end
end

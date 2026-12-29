# NEW SECTION: what a region carries from step to step, declared while its equations bind

"""
    TimeHistory()

The quantities a region carries through a time step, declared as its algorithm and models bind: what a `Time`
term integrates (`integrated!`), what a term reads explicitly (`extrapolated!`), what an equation without a `Time` term
solves (`held!`), old values (`old`) and rates (`keep_rate!`). `TimeLevels(history, scheme)` makes of them what
the driver steps.
"""
struct TimeHistory
    old::Vector{Pair}          # φ => its old level
    solved::Vector{Pair}       # φ => its value at the last solve of a midpoint scheme
    extrapolated::Vector{Pair} # φ => the range its predicted values are checked against (`nothing`: the sign test)
    weights::Vector{Pair}      # φ => the coefficient w of its Time term: wφ is what is integrated
    explicit::Vector{AbstractField} # unknowns of explicit equations: a step takes them from tⁿ to tⁿ⁺¹
    held::Vector{AbstractField}
    rates::Vector{NamedTuple}  # (; phi, weight, rate, source) of a Time term, (; result, part) of a rate()
    stepped::Base.RefValue{Bool} # the driver has them: no other old level is kept
    closed::Base.RefValue{Bool}  # between two steps: a rate the scheme keeps is that it ended the step with
end
TimeHistory() = TimeHistory(Pair[], Pair[], Pair[], Pair[], AbstractField[], AbstractField[], NamedTuple[], Ref(false), Ref(true))

_find(pairs, φ) = (i = findfirst(p -> p.first === φ, pairs); isnothing(i) ? nothing : pairs[i].second)
_declare!(pairs, φ, x) = (any(p -> p.first === φ, pairs) || push!(pairs, φ => x); nothing)
_level!(pairs, φ) = @something(_find(pairs, φ), (push!(pairs, φ => zero(φ)); last(pairs).second))

"""
    old(history, φ, k=1)

The old level `k` of `φ`, made on the first request: its value at the start of the step, before any prediction, or
`k - 1` steps before.
"""
old(h::TimeHistory, φ, k::Integer) = k == 1 ? old(h, φ) : old(h, old(h, φ, k - 1)) # level k is level 1 of level k - 1
function old(h::TimeHistory, φ)
    h.stepped[] && isnothing(_find(h.old, φ)) && throw(ArgumentError("an old value or a rate is named that was not when the simulation was built, behind a condition that " *
        "was false then: name it outside the `if`, `φ₀ = old(φ)`"))
    _level!(h.old, φ)
end
old(h::TimeHistory, φ::Union{ConstantScalar,Stored}) = φ

# the value of φ where a midpoint scheme last solved it, before the advance to tⁿ⁺¹
last_solved(h::TimeHistory, φ) = _level!(h.solved, φ)

# φ is read explicitly: each step starts it on the line through its last values, checked against `range` (`nothing`: they
# keep the sign of the old level; a vector is not checked)
extrapolated!(h::TimeHistory, φ, range=nothing) = _declare!(h.extrapolated, φ, range)
# the unknown φ of a Time term, of which `weight*φ` is integrated
integrated!(h::TimeHistory, φ, weight::ScalarField) = _declare!(h.weights, φ, weight)
integrated!(h::TimeHistory, φ, weight) = nothing # a constant
# φ is stepped by an explicit integrator, from tⁿ to tⁿ⁺¹
explicit!(h::TimeHistory, φ) = (any(x -> x === φ, h.explicit) || push!(h.explicit, φ); nothing)
# φ is the solution of an equation without a Time term, which holds where the scheme solves
held!(h::TimeHistory, φ) = (any(x -> x === φ, h.held) || push!(h.held, φ); nothing)

# the rate of `weight*phi` a scheme keeps, and the source array the assembly reads, made at the start of each step
function keep_rate!(h::TimeHistory, phi, weight, rate, source)
    old(h, phi); old(h, weight)
    push!(h.rates, (; phi, weight, rate, source))
    nothing
end
# the result of the rate of an explicit quantity and `part`, the rate before it that enters its evaluation: the old level
# of the result, or the sum over the stages of a multi-stage step
keep_rate!(h::TimeHistory, result, part=old(h, result)) = (old(h, result); push!(h.rates, (; result, part)); part)
# the source array of the rate of φ
rate_source(h::TimeHistory, φ) = only(r.source for r ∈ h.rates if hasproperty(r, :phi) && r.phi === φ)

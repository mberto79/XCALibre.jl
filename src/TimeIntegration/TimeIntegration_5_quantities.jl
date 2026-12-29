# NEW SECTION: the start of a step

# the check of a predicted value x against the value xⁿ (or the last solved) it was extrapolated from, kept where it fails
struct SignCheck end # a scalar: the sign of xⁿ, and not zero
struct RangeCheck{T}
    lo::T
    hi::T
end
@inline checked(::Nothing, x, xn) = x
@inline checked(::SignCheck, x, xn) = ifelse((x > 0 && xn > 0) || (x < 0 && xn < 0), x, xn) # x*xn underflows
@inline checked(c::RangeCheck, x, xn) = ifelse(c.lo <= x <= c.hi, x, xn)
_check(f::Union{ScalarField,FaceScalarField}, ::Nothing) = SignCheck()
_check(f, ::Nothing) = nothing
_check(f, (lo, hi)) = (T = eltype(first(arrays(f))); RangeCheck(T(lo), T(hi)))

# a quantity read explicitly starts the step on the line through its last two values, or its last two solves
struct Extrapolation{C,S}
    check::C
    solved::S # per component, its value at the last solve of a midpoint scheme, else `nothing`
end
Adapt.@adapt_structure Extrapolation

# NEW SECTION: the end of a step, xⁿ⁺¹ from the value the solve leaves

struct Solution{W} # solved at tⁿ⁺ᵅᶠ; `weight` (w, wⁿ): wx is integrated
    weight::W
end
struct RateValue end # a rate evaluated at tⁿ⁺ᵅᵐ
struct EndValue end  # at tⁿ⁺¹ already
fraction(::Solution, (αm, αf, γ)) = αf
fraction(::RateValue, (αm, αf, γ)) = αm
fraction(::EndValue, (αm, αf, γ)) = one(αf)
weight(e::Solution) = e.weight
weight(e) = nothing

# NEW SECTION: quantities

# a field with its old levels, how a step starts and how it ends
struct Carried{V,L,P,E,K}
    values::V # component arrays
    levels::L # per component, the levels old(φ), old(φ, 2), ...
    start::P  # an Extrapolation; `nothing`: from φⁿ
    stop::E
    track::K
end
# the solution of an equation without a Time term: under a midpoint scheme it stays at tⁿ⁺ᵅᶠ from step to step, `before`
# holding it there while the field holds the value written at tⁿ⁺¹
struct Held{V,B,K}
    values::V
    before::B
    track::K
end
# the rates of an integrated product wφ (per component, that of the step before and those of the stages of a multi-stage
# step) and the source array its assembly reads
struct KeptRates{V,W,VO,WO,D,B}
    values::V
    weight::W
    values0::VO
    weight0::WO
    rates::D
    source::B
end
# the rates of an explicit quantity at the stages of a multi-stage step, and their sum its evaluation reads
struct StageRates{R,D,K} # arrays of each component, as KeptRates
    result::R
    rates::D # the first the old level of the result
    part::R
    track::K
end

# what the driver steps: the quantities of a region, and `derive()`, what follows from them after a midpoint advance
struct TimeLevels{S,L,H,R,D,I}
    scheme::S
    carried::L
    held::H
    rates::R
    results::D
    derive::I
end

"""
    TimeLevels(history, scheme; derive=nothing)

The quantities `history` declared, as the driver steps them under `scheme`: `begin_step!`, `next_stage!`, `end_step!`, `reject_step!`.
"""
function TimeLevels(h::TimeHistory, s::TimeScheme; derive=nothing)
    M = n_stages(s)
    previous_levels(s) == 0 && return TimeLevels(s, (), (), (), (), nothing)
    isempty(h.explicit) || M == 1 || throw(ArgumentError("$(nameof(typeof(s))) solves each step in stages; " *
        "an equation with an explicit `integrator` steps over the whole of it: use another time scheme"))
    midpoint = s isa AlphaScheme
    among(φ, list) = any(x -> x === φ, list)
    listed = isnothing(predictor(s)) ? Pair[] : [q for q ∈ h.extrapolated if !isempty(arrays(q.first)) && !among(q.first, h.explicit)]
    extrapolated = [Carried(h, f, Extrapolation(_check(f, range), midpoint ? arrays(last_solved(h, f)) : nothing)) for (f, range) ∈ listed]
    deeper = last.(h.old) # the levels of another field shift with it
    kept = [Carried(h, f, nothing) for (f, _) ∈ h.old if !among(f, deeper) && !among(f, first.(listed))]
    # a field advanced as wφ reads w where the scheme solves: it goes before w
    carried = sort!([extrapolated; kept]; by=q -> isnothing(weight(q.stop)))
    TimeLevels(s, Tuple(carried), midpoint ? Tuple(Held(arrays(p), arrays(last_solved(h, p)), Fields.track(p)) for p ∈ h.held) : (),
        Tuple(KeptRates(h, r, M) for r ∈ h.rates if hasproperty(r, :source)),
        Tuple(StageRates(h, r, M) for r ∈ h.rates if M > 1 && hasproperty(r, :result)), isnothing(predictor(s)) ? nothing : derive)
end
function Carried(h::TimeHistory, φ, start)
    levels = map(arrays, _levels(h, old(h, φ)))
    Carried(arrays(φ), ntuple(c -> map(l -> l[c], levels), length(first(levels))), start, _ending(h, φ), Fields.track(φ))
end
function _ending(h, φ)
    any(x -> x === φ, h.explicit) && return EndValue()
    any(r -> hasproperty(r, :result) && r.result === φ, h.rates) && return RateValue()
    w = _find(h.weights, φ)
    Solution(isnothing(w) ? nothing : (w.values, old(h, w).values))
end
# a level and the levels kept of it in turn (old(φ, k + 1) is the old level of old(φ, k))
_levels(h, o) = (l = _find(h.old, o); isnothing(l) ? (o,) : (o, _levels(h, l)...))
function KeptRates(h::TimeHistory, r, stages)
    rates = (arrays(r.rate), ntuple(_ -> arrays(zero(r.rate)), stages - 1)...)
    KeptRates(arrays(r.phi), r.weight, arrays(old(h, r.phi)), old(h, r.weight),
        ntuple(c -> map(d -> d[c], rates), length(first(rates))), arrays(r.source))
end
StageRates(h::TimeHistory, r, stages) = StageRates(arrays(r.result),
    (arrays(old(h, r.result)), ntuple(_ -> arrays(zero(r.result)), stages - 1)...), arrays(r.part), Fields.track(r.result))

# NEW SECTION: the quantities through a step

# the levels shifted and predicted to where the scheme solves, a held field back there, then the sources made from the
# levels and rates; `ratio` of the line predicted on to the line it is drawn through, `cold` with no old level yet
function begin_step!(tl::TimeLevels, c::Clock, ratio, cold)
    step, α = StepData(c), last_fraction(tl.scheme, c)
    foreach(q -> shift!(q, ratio, α, cold), tl.carried)
    cold || foreach(q -> foreach(copyto!, q.values, q.before), tl.held)
    make_sources!(tl, step, 1)
    count_writes!(tl)
end
# what the levels step was written: the values made from it follow
count_writes!(tl) = foreach(q -> isnothing(q.track) || (q.track.writes += 1), (tl.carried..., tl.held..., tl.results...))

# at the end of a step of a midpoint scheme: the rates from the solution, then every quantity advanced to tⁿ⁺¹, what is
# derived from them, and each held field written there; `step`, from before the clock closed it
end_step!(tl::TimeLevels, step, c::Clock, w::StepWindow) = nothing
function end_step!(tl::TimeLevels{<:AlphaScheme}, step, c::Clock, w::StepWindow)
    α = step_alphas(tl.scheme, step)
    foreach(q -> update_rate!(q, (one(step.dt),), tl.scheme, step), tl.rates)
    foreach(q -> advance!(q, fraction(q.stop, α)), tl.carried)
    αf = α[2]
    count_writes!(tl)
    isone(αf) || tl.derive()
    foreach(q -> advance!(q, (1 - αf)*c.dt/w.interval), tl.held) # from the two last solves
    count_writes!(tl)
end
end_step!(tl::TimeLevels{<:MultistageScheme}, step, c::Clock, w::StepWindow) = end_stage!(tl, step, n_stages(tl.scheme))

# before the solve of `stage`, the one before it solved: its rate kept, the fields read explicitly on the line from φⁿ
# through its solution to the time of this one, and the sources made from the rates
function next_stage!(tl::TimeLevels, c::Clock, stage)
    step = StepData(c)
    at = stage_tableau(tl.scheme, step).c
    end_stage!(tl, step, stage - 1)
    predict!(tl, at[stage - 1]/at[stage])
    make_sources!(tl, step, stage)
    count_writes!(tl)
end
# the rates of `stage`; that of the last, at tⁿ⁺¹, is the first of the next step
function end_stage!(tl, step, stage)
    a, into = rate_weights(tl.scheme, step, stage), mod1(stage + 1, n_stages(tl.scheme))
    foreach(q -> update_rate!(q, a, tl.scheme, step, into), tl.rates)
    foreach(q -> foreach(copyto!, q.rates[into], q.result), tl.results)
end
predict!(tl, α) = foreach(q -> isnothing(q.start) || advance!(q, α, nothing), tl.carried)

# the step again with the smaller `dt`: φⁿ and the rate at tⁿ are still held; the line from φⁿ through the rejected
# solution predicts the fields read explicitly, the others start from φⁿ as in any step
function reject_step!(tl::TimeLevels, c::Clock, dt)
    predict!(tl, c.dt/(first_fraction(tl.scheme, StepData(c))*dt))
    foreach(q -> isnothing(q.start) && foreach(copyto!, q.values, map(first, q.levels)), tl.carried)
    count_writes!(tl)
    isnothing(tl.derive) || tl.derive()
    nothing
end

# NEW SECTION: the error of a step

# per Time term, the weighted sums of squares of Δt Σⱼ eⱼFⱼ/w, φ and φⁿ over the values `owned` keeps, `V` their weights
function error_sums!(tl::TimeLevels, c::Clock, V, owned)
    step, M = StepData(c), n_stages(tl.scheme)
    a, e = rate_weights(tl.scheme, step, M), map(typeof(step.dt), stage_tableau(tl.scheme, step).e)
    rates = filter(q -> length(first(q.values)) == length(V), tl.rates) # not the face fluxes
    sums = map(rates) do q
        _step_error!(q, a, e, tl.scheme, step)
        map(xs -> sum(x -> _weighted_square(owned(x), owned(V)), xs), (q.source, q.values, q.values0))
    end
    collect(typeof(step.dt), Iterators.map(plain, Iterators.flatten(sums)))
end
_weighted_square(x, v) = isempty(x) ? zero(eltype(x)) : mapreduce((x, v) -> v*x^2, +, x, v) # a rank may own no cells
# the largest over the Time terms of the ratio of their root mean squares, from the sums over the ranks
largest_error(s) = maximum(k -> (n = max(s[k + 1], s[k + 2]); iszero(n) ? n : sqrt(s[k]/n)), 1:3:length(s); init=zero(eltype(s)))
# into the source array, free once the last stage is solved
function _step_error!((; values, weight, values0, weight0, rates, source)::KeptRates, a, e, s, step)
    foreach(values, values0, rates, source) do x, x0, d, r
        foreach_cell(r) do i
            @inbounds begin
                F = next_rate(s, weight[i]*x[i], weight0[i]*x0[i], _rate_sum(a, d, i), step)
                r[i] = step.dt*(_rate_sum(Base.front(e), d, i) + last(e)*F)/weight[i]
            end
        end
    end
end

# NEW SECTION: rates and sources

# the weights of the kept rates in the solve of `stage`: a one-stage scheme reads that of the step before
rate_weights(s, step, stage) = (one(step.dt),)
rate_weights(s::MultistageScheme, step, stage) = map(typeof(step.dt), stage_tableau(s, step).a[stage])

function make_sources!(tl::TimeLevels, step, stage)
    a = rate_weights(tl.scheme, step, stage)
    foreach(q -> make_source!(q, a, tl.scheme, step), tl.rates)
    foreach(q -> foreach((part, rates...) -> part .= OldSum(a).(rates...), q.part, q.rates...), tl.results)
end
make_source!(q::KeptRates, a, s, step) =
    launch!(_make_source!, length(first(q.values)), q.values0, q.weight0, q.rates, q.source, a, s, step)
# the rate after the solve of `stage`, kept as the `into`-th
update_rate!(q::KeptRates, a, s, step, into=1) = launch!(_update_rate!, length(first(q.values)), q.values, q.weight,
    q.values0, q.weight0, q.rates, map(d -> d[into], q.rates), a, s, step)

# per component: the source from wⁿφⁿ and the rates kept; the rate at tⁿ⁺¹ (or of a stage) from wφ where it was solved
@kernel function _make_source!(x0, w0, rates, source, a, s, step)
    i = @index(Global)
    map((x0, d, b) -> (@inbounds b[i] = ddt_source(s, (w0[i]*x0[i],), _rate_sum(a, d, i), one(eltype(b)), step)), x0, rates, source)
end
@kernel function _update_rate!(x, w, x0, w0, rates, target, a, s, step)
    i = @index(Global)
    map((x, x0, d, t) -> (@inbounds t[i] = next_rate(s, w[i]*x[i], w0[i]*x0[i], _rate_sum(a, d, i), step)), x, x0, rates, target)
end
@inline _rate_sum(a, rates, i) = old_sum(a, map(d -> (@inbounds d[i]), rates))

# NEW SECTION: levels

# whole arrays, ghost cells included; one launch per field
function shift!(q::Carried, r, α, cold)
    x = first(q.values)
    launch!(_shift!, length(x), q.values, q.levels, q.start, weight(q.stop), eltype(x)(r), eltype(x)(α), cold)
end
@kernel function _shift!(values, old, start, weight, r, α, cold)
    i = @index(Global)
    _shift_cell!(start, values, old, weight, r, α, cold, i)
end
@inline _shift_cell!(::Nothing, values, old, weight, r, α, cold, i) =
    map((x, levels) -> (@inbounds _push_level!(levels, x[i], cold, i)), values, old)
@inline function _shift_cell!((; check, solved)::Extrapolation, values, old, weight, r, α, cold, i)
    a = isnothing(solved) ? α : _solved_fraction(weight, α, i)
    map(values, old, isnothing(solved) ? map(_ -> nothing, values) : solved) do x, levels, s
        @inbounds begin
            xn = x[i]
            y, y0 = _line!(s, xn, first(levels)[i], a, cold, i)
            _push_level!(levels, xn, cold, i)
            cold || (x[i] = checked(check, extrapolate(LinearExtrapolation(), y, y0, r), y))
        end
        nothing
    end
end
# the two values a prediction goes through: φⁿ and φⁿ⁻¹, or those of the last two solves, the last taken back from φⁿ
@inline _line!(::Nothing, x, x0, a, cold, i) = x, x0
@inline function _line!(solved, x, x0, a, cold, i)
    y, y0 = cold ? x : advance(x, x0, inv(a)), @inbounds solved[i]
    @inbounds solved[i] = y
    y, y0
end
# level k takes level k - 1 and level 1 takes x; a cold step sets every level to x
@inline _push_level!(levels::Tuple{Any}, x, cold, i) = (@inbounds first(levels)[i] = x; nothing)
@inline function _push_level!(levels::Tuple, x, cold, i)
    @inbounds _push_level!(Base.tail(levels), cold ? x : first(levels)[i], cold, i)
    @inbounds first(levels)[i] = x
    nothing
end

# xⁿ⁺¹ from x at tⁿ⁺ᵅ and xⁿ under the field's check; of a product wx, x with α wⁿ⁺¹/wⁿ⁺ᵅ
function advance!(q::Carried, α::Real, w=weight(q.stop))
    isone(α) && return nothing
    x = first(q.values)
    launch!(_advance!, length(x), q.values, map(first, q.levels), isnothing(q.start) ? nothing : q.start.check, eltype(x)(α), w)
end
@kernel function _advance!(values, old, check, α, weight)
    i = @index(Global)
    a = _product_fraction(weight, α, i)
    map((x, x0) -> (@inbounds x[i] = checked(check, advance(x[i], x0[i], a), x[i])), values, old)
end
@inline _product_fraction(::Nothing, α, i) = α
@inline _product_fraction((w, w0), α, i) = @inbounds α*advance(w[i], w0[i], α)/w[i]
# the same from w at tⁿ⁺¹
@inline _solved_fraction(::Nothing, α, i) = α
@inline _solved_fraction((w, w0), α, i) = @inbounds α*w[i]/advance(w[i], w0[i], inv(α))

function advance!(q::Held, a::Real)
    x = first(q.values)
    launch!(_extrapolate!, length(x), q.values, q.before, eltype(x)(a))
end
@kernel function _extrapolate!(values, before, a)
    i = @index(Global)
    map((x, b) -> (@inbounds (y = x[i]; x[i] = extrapolate(LinearExtrapolation(), y, b[i], a); b[i] = y)), values, before)
end

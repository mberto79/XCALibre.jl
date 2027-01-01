# NEW SECTION. Time scheme of a region

# one scheme per region; a transient region made without `Configuration` numerics (a model test) steps with Euler
function time_scheme(numerics, transient)
    transient || return SteadyState()
    s = hasproperty(numerics, :time) ? numerics.time : SteadyState()
    s isa SteadyState ? Euler() : s
end

# NEW SECTION. Old levels kept by the driver


# the check of a predicted value x against the value φⁿ (or the last solved) it was extrapolated from, kept where it fails
struct SignCheck end # a cell scalar: the sign of φⁿ, and not zero
struct RangeCheck{T}
    lo::T
    hi::T
end
@inline checked(::Nothing, x, xn) = x
@inline checked(::SignCheck, x, xn) = ifelse((x > 0 && xn > 0) || (x < 0 && xn < 0), x, xn) # x*xn underflows
@inline checked(c::RangeCheck, x, xn) = ifelse(c.lo <= x <= c.hi, x, xn)
_check(f::Union{ScalarField,FaceScalarField}, ::Nothing) = SignCheck() # a face scalar: the face view of a cell scalar
_check(f, ::Nothing) = nothing # vectors and tensors
_check(f, (lo, hi)) = (T = eltype(first(arrays(f))); RangeCheck(T(lo), T(hi)))

# a field with its old levels, as the scheme predicts, checks and advances it
struct OldLevel{S,O,L,P,C,A,R}
    src::S          # component arrays
    old::O          # per component, the levels old(φ), old(φ, 2), ...
    solved::L       # per component, its value at the last solve, where a midpoint scheme predicts from; else `nothing`
    predictor::P    # `nothing`: the levels are only kept
    check::C        # of the predicted and advanced values
    alpha::A        # advanced with α_f (`Val(:f)`, solved at tⁿ⁺ᵅᶠ), α_m (`Val(:m)`, a rate at tⁿ⁺ᵅᵐ) or not (`Val(:end)`, at tⁿ⁺¹)
    rho::R          # (ρ, ρⁿ) of its Time term, `nothing` for unit density
end
function OldLevel(region, f; predictor=nothing, check=nothing, alpha=Val(:f), solved=nothing)
    levels = map(arrays, _levels(region, old(region, f)))
    ρ = conserved_density(region, f)
    rho = isnothing(ρ) ? nothing : (ρ.values, old(region, ρ).values)
    OldLevel(arrays(f), ntuple(c -> map(l -> l[c], levels), length(first(levels))),
        isnothing(solved) ? nothing : arrays(solved), predictor, check, alpha, rho)
end
_alpha((αm, αf, γ), ::Val{:f}) = αf
_alpha((αm, αf, γ), ::Val{:m}) = αm
_alpha((αm, αf, γ), ::Val{:end}) = one(αf)

# a level and the levels kept of it in turn (old(φ, k + 1) is the old level of old(φ, k))
function _levels(region, o)
    i = findfirst(q -> q.first === o, region.old_levels)
    isnothing(i) ? (o,) : (o, _levels(region, region.old_levels[i].second)...)
end

# the rates a Time term keeps (per component, that of the step before and those of the stages of a multi-stage step) and
# the source array its assembly reads, with the arrays of ρφ and its old level they are made from
struct RateLevel{Q,R,QO,RO,D,B}
    q::Q
    rho::R
    q0::QO
    rho0::RO
    rates::D
    source::B
end
function RateLevel(region, r, stages)
    rates = (arrays(r.rate), ntuple(_ -> arrays(zero(r.rate)), stages - 1)...)
    RateLevel(arrays(r.phi), r.rho, arrays(old(region, r.phi)), old(region, r.rho),
        ntuple(c -> map(d -> d[c], rates), length(first(rates))), arrays(r.source))
end

# the rates of an explicit quantity (`rate(q)`) at the stages of a multi-stage step, and their sum its evaluation reads
struct ResultLevel{R,D}
    result::R
    rates::D # the first the old level of the result
    part::R
end
ResultLevel(region, r, stages) = ResultLevel(r.result.values,
    (old(region, r.result).values, ntuple(_ -> zero(r.result).values, stages - 1)...), r.part.values)

# a field an algorithm solves as a constraint (incompressible pressure): under a midpoint scheme it stays at tⁿ⁺ᵅᶠ
# from step to step, `before` holding it there while the field holds the value written at tⁿ⁺¹
struct ConstraintLevel{S,B}
    src::S
    before::B
end
ConstraintLevel(region::Region, f) = ConstraintLevel(arrays(f), arrays(last_solved(region, f)))

# a region's levels, built at bind; `derive()` after a midpoint advance. The clock belongs to every region: what a step
# does to it (open_step!, evaluate_at!, close_step!) is apart from what it does to the levels
struct TimeLevels{S,L,R,D,C,I}
    scheme::S
    levels::L      # one per field with an old level: shifted, predicted from the second step on
    sources::R     # the rates of the Time terms, under a scheme that keeps them
    results::D     # those of explicit quantities, under a multi-stage scheme
    constraints::C # held at tⁿ⁺ᵅᶠ, written at tⁿ⁺¹
    derive::I
end

function TimeLevels(region::Region, transient::Bool; derive=nothing, constraints=())
    scheme = time_scheme(region.numerics, transient)
    previous_levels(scheme) == 0 && return TimeLevels(scheme, (), (), (), (), nothing)
    p = predictor(scheme)
    # an explicit equation starts from φⁿ and ends at tⁿ⁺¹: its unknown is neither predicted nor advanced
    explicit = Base.IdSet{Any}(e.unknown for e ∈ region.equations if e isa Equation && !isnothing(e.stepper))
    isempty(explicit) || n_stages(scheme) == 1 || throw(ArgumentError("$(nameof(typeof(scheme))) solves each step in stages; " *
        "an equation with an explicit `integrator` steps over the whole of it: use another time scheme"))
    midpoint = scheme isa AlphaScheme
    # φⁿ⁺¹ = 2φⁿ⁺¹ᐟ² - φⁿ carries oscillations the scheme does not damp, and what a step reads explicitly would feed them:
    # it starts from the values of the last solves, its unknowns too (their non-orthogonal and deferred corrections)
    advanced(e) = e isa Equation && isnothing(e.stepper) && !isnothing(e.time_term) && !any(f -> f === e.unknown, constraints)
    midpoint && foreach(e -> predicted!(region, e.unknown, (-Inf, Inf)), filter(advanced, region.equations))
    listed = isnothing(p) ? () : Tuple(q for q ∈ region.predicted if !isempty(arrays(q.first)) && q.first ∉ explicit)
    extrapolated = map(((f, range),) -> OldLevel(region, f; predictor=p, check=_check(f, range),
        solved=midpoint ? last_solved(region, f) : nothing), listed)
    rates = Tuple(r.result for r ∈ region.rates if !hasproperty(r, :source))
    deeper = Base.IdSet{Any}(q.second for q ∈ region.old_levels) # levels of another field shift with it
    kept = Tuple(OldLevel(region, f; alpha=f ∈ explicit ? Val(:end) : any(r -> r === f, rates) ? Val(:m) : Val(:f)) for (f, _) ∈ region.old_levels
        if f ∉ deeper && !any(q -> q.first === f, listed))
    M = n_stages(scheme)
    sources = Tuple(RateLevel(region, r, M) for r ∈ region.rates if hasproperty(r, :source))
    results = Tuple(ResultLevel(region, r, M) for r ∈ region.rates if M > 1 && hasproperty(r, :result))
    held = midpoint ? map(f -> ConstraintLevel(region, f), constraints) : ()
    # a field advanced as ρφ reads ρ at tⁿ⁺ᵅᶠ: it goes before ρ
    levels = (extrapolated..., kept...)
    TimeLevels(scheme, (filter(l -> !isnothing(l.rho), levels)..., filter(l -> isnothing(l.rho), levels)...), sources, results, held,
        isnothing(p) ? nothing : derive)
end

# the levels of a bound region; after an advance the derived fields of the models, then the algorithm's own
time_levels(region, solver, transient) = TimeLevels(region, transient;
    derive=() -> (foreach(advanced!, solver.models); advanced!(solver)), constraints=constraints(solver))

# NEW SECTION. The clock through a step of time scheme `s`: at tⁿ⁺¹ as the step opens and closes, at the evaluation time
# of its solve in between

# whether the step is cold: no old level is valid yet
function open_step!(c::Clock, s)
    cold = c.history == 0
    c.history = min(c.history + 1, history_levels(s))
    c.t_start, c.t_end = c.time - c.dt, c.time
    cold
end
# the α_f of the step before: the first step of a run is backward Euler
last_fraction(s, c) = one(c.dt)
last_fraction(s::AlphaScheme, c) = c.history > 2 ? first_fraction(s, StepData(c)) : one(c.dt)
# the ratio of the line a step predicts on to the line it is drawn through, tⁿ⁻¹ to tⁿ or the last two solves
prediction_ratio!(c::Clock, s) = first_fraction(s, StepData(c))*Float64(c.dt)/Float64(c.dt_prev)
function prediction_ratio!(c::Clock, s::AlphaScheme)
    before = c.interval
    c.interval = c.history < 2 ? c.dt : (1 - last_fraction(s, c))*c.dt_prev + first_fraction(s, StepData(c))*c.dt
    c.history < 2 ? one(before) : c.interval/before
end
function evaluate_at!(c::Clock, s)
    αf = first_fraction(s, StepData(c))
    isone(αf) || (c.time = c.t_end - (1 - αf)*c.dt)
    nothing
end
function evaluate_at!(c::Clock, s, stage)
    c.time = c.t_end - oftype(c.dt, 1 - stage_tableau(s, StepData(c)).c[stage])*c.dt
    nothing
end
# the step again with the smaller `dt`
reopen_step!(c::Clock, dt) = (c.dt = dt; c.time = c.t_end = c.t_start + dt; nothing)
close_step!(c::Clock, s) = nothing
close_step!(c::Clock, ::AlphaScheme) = (c.time = c.t_end; nothing)

# NEW SECTION. The levels through a step

# at the start of a step: the levels shifted and predicted to tⁿ⁺ᵅᶠ, a constraint back at tⁿ⁺ᵅᶠ, then the sources made
# from the levels and rates
function start_step!(tl::TimeLevels, c::Clock, r, cold)
    step, α = StepData(c), last_fraction(tl.scheme, c)
    foreach(l -> shift!(l, r, α, cold), tl.levels)
    cold || foreach(l -> foreach(copyto!, l.src, l.before), tl.constraints)
    stage_sources!(tl, step, 1)
end

# at the end of a step of a midpoint scheme: the rates from the solution at tⁿ⁺ᵅᶠ, then every level advanced to tⁿ⁺¹,
# the derived fields made from it and each constraint written there; `step`, from before the clock closed it
end_step!(tl::TimeLevels, step, c::Clock) = nothing
function end_step!(tl::TimeLevels{<:AlphaScheme}, step, c::Clock)
    α = step_alphas(tl.scheme, step)
    foreach(l -> update_rate!(l, (one(step.dt),), tl.scheme, step), tl.sources)
    foreach(l -> advance!(l, _alpha(α, l.alpha)), tl.levels)
    αf = α[2]
    isone(αf) || tl.derive()
    foreach(l -> advance!(l, (1 - αf)*c.dt/c.interval), tl.constraints) # from the two last solves
    nothing
end

# NEW SECTION. The stages of a multi-stage step

# before the solve of `stage`, the one before it solved: its rate kept, the fields read explicitly on the line from φⁿ
# through its solution to the time of this one, and the sources made from the rates
function next_stage!(tl::TimeLevels, c::Clock, stage)
    step = StepData(c)
    at = stage_tableau(tl.scheme, step).c
    end_stage!(tl, step, stage - 1)
    predict!(tl, at[stage - 1]/at[stage])
    stage_sources!(tl, step, stage)
end
predict!(tl, α) = foreach(l -> isnothing(l.predictor) || advance!(l, α, nothing), tl.levels)
# the rates of `stage`; that of the last, at tⁿ⁺¹, is the first of the next step
function end_stage!(tl, step, stage)
    a, into = rate_weights(tl.scheme, step, stage), mod1(stage + 1, n_stages(tl.scheme))
    foreach(l -> update_rate!(l, a, tl.scheme, step, into), tl.sources)
    foreach(l -> copyto!(l.rates[into], l.result), tl.results)
end
end_step!(tl::TimeLevels{<:MultistageScheme}, step, c::Clock) = end_stage!(tl, step, n_stages(tl.scheme))

# the step again with the smaller `dt`: φⁿ and the rate at tⁿ are still held; the line from φⁿ through the rejected
# solution predicts the fields read explicitly, the others start from φⁿ as in any step. Then the sources, once the clock
# has reopened the step
function restart_step!(tl::TimeLevels, c::Clock, dt)
    αf = first_fraction(tl.scheme, StepData(c))
    predict!(tl, c.dt/(αf*dt))
    foreach(l -> isnothing(l.predictor) && foreach(copyto!, l.src, map(first, l.old)), tl.levels)
    isnothing(tl.derive) || tl.derive()
    nothing
end
restart_sources!(tl::TimeLevels, c::Clock) = stage_sources!(tl, StepData(c), 1)

# per Time term, the volume-weighted sums of squares of Δt Σⱼ eⱼFⱼ/ρ, φ and φⁿ over this rank's cells
function error_sums!(tl::TimeLevels, c::Clock, mesh)
    step, M, V = StepData(c), n_stages(tl.scheme), mesh.cells.volume
    a, e = rate_weights(tl.scheme, step, M), map(typeof(step.dt), stage_tableau(tl.scheme, step).e)
    levels = filter(l -> length(first(l.q)) == length(V), tl.sources) # not the face fluxes
    sums = map(levels) do l
        _step_error!(l, a, e, tl.scheme, step)
        map(xs -> sum(x -> _weighted_square(owned(mesh, x), owned(mesh, V)), xs), (l.source, l.q, l.q0))
    end
    collect(typeof(step.dt), Iterators.map(plain, Iterators.flatten(sums)))
end
_weighted_square(x, v) = isempty(x) ? zero(eltype(x)) : mapreduce((x, v) -> v*x^2, +, x, v) # a rank may own no cells
# the largest over the Time terms of the ratio of their root mean squares, from the sums over the ranks
largest_error(s) = maximum(k -> (n = max(s[k + 1], s[k + 2]); iszero(n) ? n : sqrt(s[k]/n)), 1:3:length(s); init=zero(eltype(s)))
# into the source array of the level, free once the last stage is solved
function _step_error!((; q, rho, q0, rho0, rates, source), a, e, s, step)
    foreach(q, q0, rates, source) do x, x0, d, r
        foreach_cell(r) do i
            @inbounds begin
                F = next_rate(s, rho[i]*x[i], rho0[i]*x0[i], _rate_sum(a, d, i), step)
                r[i] = step.dt*(_rate_sum(Base.front(e), d, i) + last(e)*F)/rho[i]
            end
        end
    end
end

# NEW SECTION. The rates kept

# the weights of the kept rates in the solve of `stage`: a one-stage scheme reads that of the step before
rate_weights(s, step, stage) = (one(step.dt),)
rate_weights(s::MultistageScheme, step, stage) = map(typeof(step.dt), stage_tableau(s, step).a[stage])

function stage_sources!(tl::TimeLevels, step, stage)
    a = rate_weights(tl.scheme, step, stage)
    foreach(l -> make_source!(l, a, tl.scheme, step), tl.sources)
    foreach(l -> l.part .= OldSum(a).(l.rates...), tl.results)
end
make_source!(l::RateLevel, a, s, step) =
    launch!(_make_source!, length(first(l.q)), l.q0, l.rho0, l.rates, l.source, a, s, step)
# the rate after the solve of `stage`, kept as the `into`-th
update_rate!(l::RateLevel, a, s, step, into=1) =
    launch!(_update_rate!, length(first(l.q)), l.q, l.rho, l.q0, l.rho0, l.rates, map(d -> d[into], l.rates), a, s, step)

# per component: the source from ρⁿφⁿ and the rates kept; the rate at tⁿ⁺¹ (or of a stage) from ρφ at tⁿ⁺ᵅᶠ (or of it)
@kernel function _make_source!(q0, rho0, rates, source, a, s, step)
    i = @index(Global)
    map((x0, d, b) -> (@inbounds b[i] = ddt_source(s, (rho0[i]*x0[i],), _rate_sum(a, d, i), one(eltype(b)), step)), q0, rates, source)
end
@kernel function _update_rate!(q, rho, q0, rho0, rates, target, a, s, step)
    i = @index(Global)
    map((x, x0, d, t) -> (@inbounds t[i] = next_rate(s, rho[i]*x[i], rho0[i]*x0[i], _rate_sum(a, d, i), step)), q, q0, rates, target)
end
@inline _rate_sum(a, rates, i) = old_sum(a, map(d -> (@inbounds d[i]), rates))

# whole arrays, ghost cells included; one launch per field
function shift!(l::OldLevel, r, α, cold)
    x = first(l.src)
    launch!(_shift!, length(x), l.src, l.old, l.solved, l.predictor, l.check, l.rho, eltype(x)(r), eltype(x)(α), cold)
end

@kernel function _shift!(src, old, solved, p, check, rho, r, α, cold)
    i = @index(Global)
    a = isnothing(solved) ? α : _alpha_solved(rho, α, i)
    map(src, old, isnothing(solved) ? map(_ -> nothing, src) : solved) do x, levels, s
        @inbounds begin
            xn = x[i]
            y, y0 = _line!(s, xn, first(levels)[i], a, cold, i)
            _push_level!(levels, xn, cold, i)
            isnothing(p) || cold || (x[i] = checked(check, extrapolate(p, y, y0, r), y))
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

# xⁿ⁺¹ from x at tⁿ⁺ᵅ and xⁿ under the field's check; with a density ρφ advances, x with α ρⁿ⁺¹/ρⁿ⁺ᵅ
function advance!(l::OldLevel, α::Real, rho=l.rho)
    isone(α) && return nothing
    x = first(l.src)
    launch!(_advance!, length(x), l.src, map(first, l.old), l.check, eltype(x)(α), rho)
end
@kernel function _advance!(src, old, check, α, rho)
    i = @index(Global)
    a = _alpha_at(rho, α, i)
    map((x, x0) -> (@inbounds x[i] = checked(check, advance(x[i], x0[i], a), x[i])), src, old)
end
@inline _alpha_at(::Nothing, α, i) = α
@inline _alpha_at((ρ, ρ0), α, i) = @inbounds α*advance(ρ[i], ρ0[i], α)/ρ[i]
# the same from ρ at tⁿ⁺¹
@inline _alpha_solved(::Nothing, α, i) = α
@inline _alpha_solved((ρ, ρ0), α, i) = @inbounds α*ρ[i]/advance(ρ[i], ρ0[i], inv(α))

function advance!(l::ConstraintLevel, w::Real)
    x = first(l.src)
    launch!(_extrapolate!, length(x), l.src, l.before, eltype(x)(w))
end
@kernel function _extrapolate!(src, before, w)
    i = @index(Global)
    map((x, b) -> (@inbounds (y = x[i]; x[i] = extrapolate(LinearExtrapolation(), y, b[i], w); b[i] = y)), src, before)
end

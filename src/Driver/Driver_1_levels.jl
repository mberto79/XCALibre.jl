# NEW SECTION. Time scheme of a region

_time_schemes(s::Schemes) = (s.time,)
_time_schemes(schemes) = Tuple(s.time for s ∈ values(schemes) if s isa Schemes)

# one scheme per region, the one of every field with a time term (checked at bind); until 7c read from Schemes(time=...)
function time_scheme(numerics, transient)
    transient || return SteadyState()
    hasproperty(numerics, :schemes) || return Euler()
    schemes = _time_schemes(numerics.schemes)
    i = findfirst(s -> !(s isa SteadyState), schemes)
    isnothing(i) ? Euler() : schemes[i]
end

# NEW SECTION. Old levels kept by the driver

_components(f::Union{ScalarField,FaceScalarField}) = (f.values,)
_components(f::Union{VectorField,FaceVectorField}) = (f.x.values, f.y.values, f.z.values)
_components(f::TensorField) = (f.xx.values, f.xy.values, f.xz.values, f.yx.values,
    f.yy.values, f.yz.values, f.zx.values, f.zy.values, f.zz.values)
_components(f::SymmetricTensorField) = (f.xx.values, f.xy.values, f.xz.values, f.yy.values, f.yz.values, f.zz.values)
_components(::ConstantScalar) = ()

# the check of a predicted value x against the value φⁿ it was extrapolated from; where it fails φⁿ is kept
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
_check(f, (lo, hi)) = (T = eltype(first(_components(f))); RangeCheck(T(lo), T(hi)))

# component arrays of a field, of its old levels (per component, the tuple of levels: old(φ), old(φ, 2), ...), the
# predictor of the scheme (`nothing` for a field that only keeps its old levels), the check of its predicted and
# advanced values, the α it is advanced with at the end of a midpoint step (`Val(:f)` for a field solved at tⁿ⁺ᵅᶠ,
# `Val(:m)` for a rate evaluated at tⁿ⁺ᵅᵐ) and the arrays of the density ρ and ρⁿ of its Time term (`nothing`)
struct OldLevel{S,O,P,C,A,R}
    src::S
    old::O
    predictor::P
    check::C
    alpha::A
    rho::R
end
function OldLevel(region, f; predictor=nothing, check=nothing, alpha=Val(:f))
    levels = map(_components, _levels(region, old(region, f)))
    ρ = conserved_density(region, f)
    rho = isnothing(ρ) ? nothing : (ρ.values, old(region, ρ).values)
    OldLevel(_components(f), ntuple(c -> map(l -> l[c], levels), length(first(levels))), predictor, check, alpha, rho)
end
_alpha((αm, αf, γ), ::Val{:f}) = αf
_alpha((αm, αf, γ), ::Val{:m}) = αm

# a level and the levels kept of it in turn (old(φ, k + 1) is the old level of old(φ, k))
function _levels(region, o)
    i = findfirst(q -> q.first === o, region.old_levels)
    isnothing(i) ? (o,) : (o, _levels(region, region.old_levels[i].second)...)
end

# the rate a Time term keeps (per component) and the source array its assembly reads, with the arrays of ρφ and its
# old level they are made from
struct RateLevel{Q,R,QO,RO,D,B}
    q::Q
    rho::R
    q0::QO
    rho0::RO
    rate::D
    source::B
end
RateLevel(region, r) = RateLevel(_components(r.phi), r.rho, _components(old(region, r.phi)), old(region, r.rho),
    _components(r.rate), _components(r.source))

# a field an algorithm solves as a constraint (incompressible pressure): under a midpoint scheme it stays at tⁿ⁺ᵅᶠ
# from step to step, `before` holding it there while the field holds the value written at tⁿ⁺¹
struct ConstraintLevel{S,B}
    src::S
    before::B
end
function ConstraintLevel(region::Region, f)
    name = Symbol(findfirst(g -> g === f, region.fields), :_before)
    before = something(restart_field(region, name), zero(f)) # a rebind keeps it
    restart_data!(region, name, before)
    ConstraintLevel(_components(f), _components(before))
end

# a region's levels, built at bind: under a scheme with a predictor `derive()` (the derived fields of the state) at a
# cold start and after a midpoint step advanced the state; one pass per field with an old level that shifts it and, from the second step on, predicts it;
# the rates and constraints of a midpoint scheme; `t_end`, tⁿ⁺¹ while the clock is at tⁿ⁺ᵅᶠ
struct TimeLevels{S,L,R,C,I,T}
    scheme::S
    levels::L
    sources::R
    constraints::C
    derive::I
    t_end::T
end

function TimeLevels(region::Region, transient::Bool; derive=nothing, constraints=())
    scheme = time_scheme(region.numerics, transient)
    t_end = Ref(region.clock.time)
    previous_levels(scheme) == 0 && return TimeLevels(scheme, (), (), (), nothing, t_end)
    p = predictor(scheme)
    listed = isnothing(p) ? () : Tuple(q for q ∈ region.predicted if !isempty(_components(q.first)))
    extrapolated = map(((f, range),) -> OldLevel(region, f; predictor=p, check=_check(f, range)), listed)
    rates = Tuple(r.result for r ∈ region.rates if !hasproperty(r, :source))
    deeper = Base.IdSet{Any}(q.second for q ∈ region.old_levels) # levels of another field shift with it
    kept = Tuple(OldLevel(region, f; alpha=any(r -> r === f, rates) ? Val(:m) : Val(:f)) for (f, _) ∈ region.old_levels
        if f ∉ deeper && !any(q -> q.first === f, listed))
    sources = Tuple(RateLevel(region, r) for r ∈ region.rates if hasproperty(r, :source))
    held = scheme isa AlphaScheme ? map(f -> ConstraintLevel(region, f), constraints) : ()
    # a field advanced as ρφ reads ρ at tⁿ⁺ᵅᶠ: it goes before ρ
    levels = (extrapolated..., kept...)
    TimeLevels(scheme, (filter(l -> !isnothing(l.rho), levels)..., filter(l -> isnothing(l.rho), levels)...), sources, held,
        isnothing(p) ? nothing : derive, t_end)
end

# the levels of a bound region; at a cold start the derived fields of the models (the algorithm's explicit terms read
# them), then the algorithm's own
time_levels(region, solver, transient) = TimeLevels(region, transient;
    derive=() -> (foreach(derived!, solver.models); derived!(solver)), constraints=constraints(solver))

# at the start of a step: the levels shifted and predicted to tⁿ⁺ᵅᶠ, a constraint back at tⁿ⁺ᵅᶠ, then the sources made
# from the levels and rates; the clock at the evaluation time tⁿ⁺ᵅᶠ
function start_step!(tl::TimeLevels, c::Clock)
    cold = c.history == 0
    cold && !isnothing(tl.derive) && tl.derive()
    dt_prev = c.dt_prev
    c.history = min(c.history + 1, history_levels(tl.scheme))
    step = StepData(c)
    αf = step_alphas(tl.scheme, step)[2]
    r = αf*Float64(c.dt)/Float64(dt_prev)
    foreach(l -> shift!(l, cold ? nothing : l.predictor, r, cold), tl.levels)
    cold || foreach(l -> foreach(copyto!, l.src, l.before), tl.constraints)
    foreach(l -> make_source!(l, tl.scheme, step), tl.sources)
    tl.t_end[] = c.time
    isone(αf) || (c.time -= (1 - αf)*c.dt)
    nothing
end

# at the end of a step of a midpoint scheme: the rates from the solution at tⁿ⁺ᵅᶠ, then every level advanced to tⁿ⁺¹,
# the derived fields made from it and each constraint written there; the clock at tⁿ⁺¹
end_step!(tl::TimeLevels, c::Clock) = nothing
function end_step!(tl::TimeLevels{<:AlphaScheme}, c::Clock)
    step = StepData(c)
    α = step_alphas(tl.scheme, step)
    foreach(l -> update_rate!(l, tl.scheme, step), tl.sources)
    foreach(l -> advance!(l, _alpha(α, l.alpha)), tl.levels)
    αf = α[2]
    c.time = tl.t_end[]
    isone(αf) || tl.derive()
    # tⁿ⁺¹ from the two last evaluation times, tⁿ⁺ᵅᶠ and tⁿ⁻¹⁺ᵅᶠ (tⁿ after the backward-Euler first step)
    αf_prev = c.history > 2 ? αf : one(αf)
    w = (1 - αf)*c.dt/((1 - αf_prev)*c.dt_prev + αf*c.dt)
    foreach(l -> advance!(l, w), tl.constraints)
    nothing
end

make_source!(l::RateLevel, s, step) =
    launch!(_make_source!, length(first(l.q)), l.q0, l.rho0, l.rate, l.source, s, step)
update_rate!(l::RateLevel, s, step) =
    launch!(_update_rate!, length(first(l.q)), l.q, l.rho, l.q0, l.rho0, l.rate, s, step)

# per component: the source from ρⁿφⁿ and rateⁿ; the rate at tⁿ⁺¹ from ρφ at tⁿ⁺ᵅᶠ
@kernel function _make_source!(q0, rho0, rate, source, s, step)
    i = @index(Global)
    map((x0, d, b) -> (@inbounds b[i] = ddt_source(s, (rho0[i]*x0[i],), d[i], one(eltype(b)), step)), q0, rate, source)
end
@kernel function _update_rate!(q, rho, q0, rho0, rate, s, step)
    i = @index(Global)
    map((x, x0, d) -> (@inbounds d[i] = next_rate(s, rho[i]*x[i], rho0[i]*x0[i], d[i], step)), q, q0, rate)
end

# whole arrays, ghost cells included; one launch per field
function shift!(l::OldLevel, p, r, cold)
    x = first(l.src)
    launch!(_shift!, length(x), l.src, l.old, p, l.check, eltype(x)(r), cold)
end

@kernel function _shift!(src, old, p, check, r, cold)
    i = @index(Global)
    _shift_at!(src, old, p, check, r, cold, i)
end
@inline _shift_at!(::Tuple{}, ::Tuple{}, p, check, r, cold, i) = nothing
@inline function _shift_at!(src, old, p, check, r, cold, i)
    @inbounds begin
        x = first(src)[i]
        levels = first(old)
        x0 = first(levels)[i]
        _push_level!(levels, x, cold, i)
        isnothing(p) || (first(src)[i] = checked(check, extrapolate(p, x, x0, r), x))
    end
    _shift_at!(Base.tail(src), Base.tail(old), p, check, r, cold, i)
end
# level k takes level k - 1 and level 1 takes x; a cold step sets every level to x
@inline _push_level!(levels::Tuple{Any}, x, cold, i) = (@inbounds first(levels)[i] = x; nothing)
@inline function _push_level!(levels::Tuple, x, cold, i)
    @inbounds _push_level!(Base.tail(levels), cold ? x : first(levels)[i], cold, i)
    @inbounds first(levels)[i] = x
    nothing
end

# xⁿ⁺¹ from x at tⁿ⁺ᵅ and xⁿ, under the check of the field (where it fails x stays at tⁿ⁺ᵅ); with a density, ρφ is
# advanced: (ρφ)ⁿ⁺¹ = (ρφ)ⁿ + ((ρφ)ⁿ⁺ᵅ - (ρφ)ⁿ)/α, the advance of x with α ρⁿ⁺¹/ρⁿ⁺ᵅ
function advance!(l::OldLevel, α)
    isone(α) && return nothing
    x = first(l.src)
    launch!(_advance!, length(x), l.src, map(first, l.old), l.check, eltype(x)(α), l.rho)
end
@kernel function _advance!(src, old, check, α, rho)
    i = @index(Global)
    a = _alpha_at(rho, α, i)
    map((x, x0) -> (@inbounds x[i] = checked(check, advance(x[i], x0[i], a), x[i])), src, old)
end
@inline _alpha_at(::Nothing, α, i) = α
@inline _alpha_at((ρ, ρ0), α, i) = @inbounds α*advance(ρ[i], ρ0[i], α)/ρ[i]

function advance!(l::ConstraintLevel, w)
    x = first(l.src)
    launch!(_extrapolate!, length(x), l.src, l.before, eltype(x)(w))
end
@kernel function _extrapolate!(src, before, w)
    i = @index(Global)
    map((x, b) -> (@inbounds (y = x[i]; x[i] = extrapolate(LinearExtrapolation(), y, b[i], w); b[i] = y)), src, before)
end

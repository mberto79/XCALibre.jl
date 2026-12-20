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
# predictor of the scheme (`nothing` for a field that only keeps its old levels) and the check of predicted values
struct OldLevel{S,O,P,C}
    src::S
    old::O
    predictor::P
    check::C
end
function OldLevel(region, f; predictor=nothing, check=nothing)
    levels = map(_components, _levels(region, old(region, f)))
    OldLevel(_components(f), ntuple(c -> map(l -> l[c], levels), length(first(levels))), predictor, check)
end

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

# a region's step start, built at bind: the on_step_start! functions; at a cold start under a scheme with a predictor
# `initial()` (the derived fields of the initial state); the rates; then one pass per field with an old level that
# shifts it and, from the second step on, predicts it
struct TimeLevels{S,P,L,R,I}
    scheme::S
    step_start::P
    levels::L
    rates::R
    initial::I
end

function TimeLevels(region::Region, transient::Bool; initial=nothing)
    scheme = time_scheme(region.numerics, transient)
    steps = Tuple(region.step_start)
    previous_levels(scheme) == 0 && return TimeLevels(scheme, steps, (), (), nothing)
    p = predictor(scheme)
    listed = isnothing(p) ? () : Tuple(q for q ∈ region.predicted if !isempty(_components(q.first)))
    extrapolated = map(((f, range),) -> OldLevel(region, f; predictor=p, check=_check(f, range)), listed)
    deeper = Base.IdSet{Any}(q.second for q ∈ region.old_levels) # levels of another field shift with it
    kept = Tuple(OldLevel(region, f) for (f, _) ∈ region.old_levels
        if f ∉ deeper && !any(q -> q.first === f, listed))
    rates = Tuple(RateLevel(region, r) for r ∈ region.rates)
    TimeLevels(scheme, steps, (extrapolated..., kept...), rates, isnothing(p) ? nothing : initial)
end

# the levels of a bound region; at a cold start the derived fields of the models (the algorithm's explicit terms read
# them), then the algorithm's own
time_levels(region, solver, transient) =
    TimeLevels(region, transient; initial=() -> (foreach(derived!, solver.models); derived!(solver)))

function start_step!(tl::TimeLevels, c::Clock)
    foreach(f -> f(), tl.step_start)
    cold = c.history == 0
    cold && !isnothing(tl.initial) && tl.initial()
    prev = (dt=c.dt_prev, history=c.history) # the finished step, whose rate the rates complete
    c.history = min(c.history + 1, history_levels(tl.scheme))
    step = StepData(c)
    foreach(l -> update_rate!(l, tl.scheme, prev, step, cold), tl.rates) # before the shift: reads ρφⁿ⁺¹ and ρφⁿ
    r = Float64(c.dt)/Float64(prev.dt)
    foreach(l -> shift!(l, cold ? nothing : l.predictor, r, cold), tl.levels)
    nothing
end

update_rate!(l::RateLevel, s, prev, step, cold) =
    launch!(_update_rate!, length(first(l.q)), l.q, l.rho, l.q0, l.rho0, l.rate, l.source, s, prev, step, cold)

@kernel function _update_rate!(q, rho, q0, rho0, rate, source, s, prev, step, cold)
    i = @index(Global)
    _rate_at!(q, rho, q0, rho0, rate, source, s, prev, step, cold, i)
end
@inline _rate_at!(::Tuple{}, rho, ::Tuple{}, rho0, ::Tuple{}, ::Tuple{}, s, prev, step, cold, i) = nothing
@inline function _rate_at!(q, rho, q0, rho0, rate, source, s, prev, step, cold, i)
    @inbounds begin
        x = rho[i]*first(q)[i]
        d = cold ? zero(x) : next_rate(s, x, rho0[i]*first(q0)[i], first(rate)[i], prev)
        first(rate)[i] = d
        first(source)[i] = ddt_source(s, (x,), d, one(x), step)
    end
    _rate_at!(Base.tail(q), rho, Base.tail(q0), rho0, Base.tail(rate), Base.tail(source), s, prev, step, cold, i)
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

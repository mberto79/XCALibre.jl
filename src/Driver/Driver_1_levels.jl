# NEW SECTION. Time scheme of a region

_time_schemes(s::Schemes) = (_scheme_instance(s.time),)
_time_schemes(schemes) = Tuple(_scheme_instance(s.time) for s ∈ values(schemes) if s isa Schemes)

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

# component arrays of a field, of its old levels (per component, the tuple of levels: old(φ), old(φ, 2), ...), where
# the value at the step start goes (`src`, or a model's lag copy) and the predictor of the scheme (`nothing` for a
# field that only keeps its old levels)
struct OldLevel{S,O,D,P}
    src::S
    old::O
    dst::D
    predictor::P
end
_source(p::Pair) = p.second
_source(f) = f
_destination(p::Pair) = p.first
_destination(f) = f
function OldLevel(region, f, p)
    levels = map(_components, _levels(region, old(region, _source(f))))
    OldLevel(_components(_source(f)), ntuple(c -> map(l -> l[c], levels), length(first(levels))),
        _components(_destination(f)), p)
end

# a level and the levels kept of it in turn (old(φ, k + 1) is the old level of old(φ, k))
function _levels(region, o)
    i = findfirst(q -> q.first === o, region.old_levels)
    isnothing(i) ? (o,) : (o, _levels(region, region.old_levels[i].second)...)
end

# a region's step start, built at bind: the on_step_start! functions, then one pass per field with an old level
# (old(φ), and predict! under a scheme with a predictor) that shifts it and predicts it from the second step on
struct TimeLevels{S,P,L,I}
    scheme::S
    step_start::P
    levels::L
    initial::I
end

function TimeLevels(region::Region, transient::Bool)
    scheme = time_scheme(region.numerics, transient)
    steps = Tuple(region.step_start)
    previous_levels(scheme) == 0 && return TimeLevels(scheme, steps, (), ())
    p = predictor(scheme)
    listed = isnothing(p) ? () : Tuple(f for f ∈ region.predicted if !isempty(_components(_source(f))))
    extrapolated = map(f -> OldLevel(region, f, p), listed)
    deeper = Base.IdSet{Any}(q.second for q ∈ region.old_levels) # levels of another field shift with it
    kept = Tuple(OldLevel(region, f, nothing) for (f, _) ∈ region.old_levels
        if f ∉ deeper && !any(q -> _source(q) === f, listed))
    TimeLevels(scheme, steps, (extrapolated..., kept...), isnothing(p) ? () : Tuple(region.initial))
end

function start_step!(tl::TimeLevels, c::Clock)
    foreach(f -> f(), tl.step_start)
    cold = c.history == 0
    cold && foreach(f -> f(), tl.initial)
    r = Float64(c.dt)/Float64(c.dt_prev)
    foreach(l -> shift!(l, cold ? nothing : l.predictor, r, cold), tl.levels)
    c.history = min(c.history + 1, previous_levels(tl.scheme))
    nothing
end

# whole arrays, ghost cells included; one launch per field
function shift!(l::OldLevel, p, r, cold)
    x = first(l.src)
    launch!(_shift!, length(x), l.src, l.old, l.dst, p, eltype(x)(r), cold)
end

@kernel function _shift!(src, old, dst, p, r, cold)
    i = @index(Global)
    _shift_at!(src, old, dst, p, r, cold, i)
end
@inline _shift_at!(::Tuple{}, ::Tuple{}, ::Tuple{}, p, r, cold, i) = nothing
@inline function _shift_at!(src, old, dst, p, r, cold, i)
    @inbounds begin
        x = first(src)[i]
        levels = first(old)
        x0 = first(levels)[i]
        _push_level!(levels, x, cold, i)
        first(dst)[i] = predicted(p, x, x0, r)
    end
    _shift_at!(Base.tail(src), Base.tail(old), Base.tail(dst), p, r, cold, i)
end

# level k takes level k - 1 and level 1 takes x; a cold step sets every level to x
@inline _push_level!(levels::Tuple{Any}, x, cold, i) = (@inbounds first(levels)[i] = x; nothing)
@inline function _push_level!(levels::Tuple, x, cold, i)
    @inbounds _push_level!(Base.tail(levels), cold ? x : first(levels)[i], cold, i)
    @inbounds first(levels)[i] = x
    nothing
end

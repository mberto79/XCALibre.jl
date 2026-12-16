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
_components(::ConstantScalar) = ()

# component arrays of a field, its old level, where the value at the step start goes (`src`, or a model's lag copy)
# and the predictor of the scheme (`nothing` for a field that only keeps its old level)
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
OldLevel(region, f, p) = OldLevel(_components(_source(f)), _components(old(region, _source(f))),
    _components(_destination(f)), p)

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
    kept = Tuple(OldLevel(region, f, nothing) for (f, _) ∈ region.old_levels if !any(q -> _source(q) === f, listed))
    TimeLevels(scheme, steps, (extrapolated..., kept...), isnothing(p) ? () : Tuple(region.initial))
end

function start_step!(tl::TimeLevels, c::Clock)
    foreach(f -> f(), tl.step_start)
    cold = c.history == 0
    cold && foreach(f -> f(), tl.initial)
    r = Float64(c.dt)/Float64(c.dt_prev)
    foreach(l -> shift!(l, cold ? nothing : l.predictor, r), tl.levels)
    c.history = min(c.history + 1, previous_levels(tl.scheme))
    nothing
end

# whole arrays, ghost cells included; one launch per field
function shift!(l::OldLevel, p, r)
    x = first(l.src)
    launch!(_shift!, length(x), l.src, l.old, l.dst, p, eltype(x)(r))
end

@kernel function _shift!(src, old, dst, p, r)
    i = @index(Global)
    _shift_at!(src, old, dst, p, r, i)
end
@inline _shift_at!(::Tuple{}, ::Tuple{}, ::Tuple{}, p, r, i) = nothing
@inline function _shift_at!(src, old, dst, p, r, i)
    @inbounds begin
        x = first(src)[i]
        x0 = first(old)[i]
        first(old)[i] = x
        first(dst)[i] = predicted(p, x, x0, r)
    end
    _shift_at!(Base.tail(src), Base.tail(old), Base.tail(dst), p, r, i)
end

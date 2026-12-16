# NEW SECTION. Time scheme of a region

# xⁿ⁺¹ ≈ xⁿ + (Δtⁿ/Δtⁿ⁻¹)(xⁿ - xⁿ⁻¹)
struct LinearExtrapolation end
@inline predicted(::LinearExtrapolation, x, x0, r) = x + r*(x - x0)
@inline predicted(::Nothing, x, x0, r) = x

predictor(scheme) = nothing
predictor(::CrankNicolson) = LinearExtrapolation()
previous_levels(scheme) = 1
previous_levels(::SteadyState) = 0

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

# component arrays of a field, their old level and where the value at the step start goes (`src`, or a model's lag copy)
struct OldLevel{S,O,D}
    src::S
    old::O
    dst::D
end
OldLevel(src, dst) = OldLevel(src, map(similar, src), dst)
_old_level(f) = (x = _components(f); OldLevel(x, x))
_old_level(p::Pair) = OldLevel(_components(p.second), _components(p.first))

# a region's step start, built at bind from predict! and on_step_start!: the step_start functions, then one pass per
# field with an old level that shifts it and, under a scheme with a predictor, predicts it from the second step on
struct TimeLevels{S,P,L,I}
    scheme::S
    step_start::P
    levels::L
    initial::I
end

function TimeLevels(region::Region, transient::Bool)
    scheme = time_scheme(region.numerics, transient)
    isnothing(predictor(scheme)) && return TimeLevels(scheme, Tuple(region.step_start), (), ())
    TimeLevels(scheme, Tuple(region.step_start),
        Tuple(_old_level(f) for f ∈ region.predicted if !isempty(_components(f isa Pair ? f.second : f))),
        Tuple(region.initial))
end

function start_step!(tl::TimeLevels, c::Clock)
    foreach(f -> f(), tl.step_start)
    cold = c.history == 0
    cold && foreach(f -> f(), tl.initial)
    p = cold ? nothing : predictor(tl.scheme)
    r = Float64(c.dt)/Float64(c.dt_prev)
    foreach(l -> shift!(l, p, r), tl.levels)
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

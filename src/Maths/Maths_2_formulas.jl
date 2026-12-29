# NEW SECTION: calls inside a function marked @maths

# what a call gives: an operator of the framework reads its fields whole and has a method of its own; the functions of `pointwise` act on the
# values at a point; any other function is called as it is
apply(self, f::F, args...; kw...) where F = pointwise(f) && any(_varies, args) ? Broadcast.broadcasted(f, map(_operand, args)...) : f(map(_done, args)...; map(_done, values(kw))...)
# `false` is no term: what is added to it or subtracted from it stays, and its product is none
apply(self, ::typeof(*), x, b::Bool) = b ? _done(x) : false
apply(self, ::typeof(*), b::Bool, x) = b ? _done(x) : false
apply(self, ::typeof(*), a::Bool, b::Bool) = a & b
apply(self, f::Union{typeof(+),typeof(-)}, x, b::Bool) = b ? apply(self, f, x, 1) : x
apply(self, ::typeof(+), b::Bool, x) = b ? apply(self, +, 1, x) : x
apply(self, ::typeof(-), b::Bool, x) = b ? apply(self, -, 1, x) : apply(self, -, x)
apply(self, f::Union{typeof(+),typeof(-)}, a::Bool, b::Bool) = f(a, b)
apply(self, ::typeof(-), b::Bool) = b ? -1 : false
apply(self, f::Union{typeof(+),typeof(*)}, a, b, c, xs...) = apply(self, f, apply(self, f, a, b), c, xs...)
_varies(x) = x isa Union{AbstractField,AbstractArray{<:StaticArray},AbstractVector{<:Real},Broadcast.Broadcasted,NamedValue} && !(x isa StaticArray)
_operand(x::Union{AbstractField,Number,AbstractArray,Broadcast.Broadcasted,Type}) = x
_operand(x::NamedValue) = Live(x)
_operand(x) = Ref(x)

"""
    pointwise(f)

Whether the function `f` of values acts on fields point by point without a dot in a function marked [`@maths`](@ref), as `sqrt(k)`; `f.(k)` always does.
"""
pointwise(f) = false
for f ∈ (+, -, *, /, ^, ⋅, ×, sqrt, cbrt, exp, log, abs, abs2, sin, cos, tan, tanh, min, max, clamp, sign, inv, ifelse, <, >, ≤, ≥, !=, &, |, !,
        adjoint, transpose, norm, normalize, tr, det, symm, skew, dev, dev2, magsqr, tangential)
    @eval pointwise(::typeof($f)) = true
end

# a formula finished; its object is kept at each place of the code, and made again only for other fields or constants
_done(x) = x
_done(bc::Broadcast.Broadcasted) = _formula(bc)
mutable struct Memo
    from::Any
    formula::Any
end
_done(self, x, place) = x
function _done(self, bc::Broadcast.Broadcasted, place)
    memo = get!(() -> Memo(nothing, nothing), self.cache, place)::Memo
    memo.from === bc && return memo.formula
    memo.formula = _formula(bc)
    memo.from = bc
    memo.formula
end
# f.(args...) as a formula
dotted(self, f::F, args...) where F = any(_varies, args) ? Broadcast.broadcasted(f, map(_operand, args)...) : f.(args...)

# NEW SECTION: numbers read where a formula is evaluated

"""
    Live(read)

A number that changes from step to step, read each time a formula of it is evaluated: `Δt`, `time`, a named value of a model. `x[]` is the number now.
"""
struct Live{S,T} <: AbstractScalarField
    source::S
    type::Type{T}
end
Live(v::NamedValue{T}) where T = Live(v, T)
Base.getindex(x::Live) = convert(x.type, _now(x.source))
Base.getindex(x::Live, i::Integer) = x[]
Base.length(::Live) = 1
_now(v::NamedValue) = v[]
struct OldValue{V} value::V end
_now(v::OldValue) = v.value.old
struct StepSize{C} clock::C end
struct TimeNow{C} clock::C end
_now(s::StepSize) = s.clock.dt
_now(t::TimeNow) = t.clock.time
Adapt.adapt_structure(::KernelView, x::Live) = uniform_value(x[])
uniform_value(x::Number) = ConstantScalar(x)
uniform_value(x::StaticVector{3}) = ConstantVector(x...)
Fields.value_type(x::Live) = eltype(x.type)
Fields._check_lengths(n, ::Live) = nothing
_visit(v, ::Live) = (v.timed[] = true; nothing)
_visit(v, x::Live{<:NamedValue}) = _visit(v, x.source)

# NEW SECTION: storing

"""
    store!(self, φ, x)

`φ .= x` in a function marked [`@maths`](@ref): the values of the formula `x` of the present fields, those at the faces for a face field.
"""
function store!(self, φ::AbstractField, x)
    RECORDING[] && return (_on_the(self, φ, x); φ)
    x = refresh_reads!(self.region, _on_the(self, φ, x))
    φ .= x
    _after_store!(self.region, φ)
    φ
end
# several fields from one function of the point
store!(self, φs::Tuple{Vararg{AbstractField}}, x) = (store!(self, StateField(NamedTuple{ntuple(k -> Symbol(:_, k), length(φs))}(φs)), x); φs)
store!(self, φ, x) = φ isa AbstractArray ? (φ .= _done(x)) : throw(ArgumentError("`.=` stores into a field, and this is $(_kind_of(φ)): name a new quantity with `=`"))
_kind_of(φ) = φ isa Number ? "a number" : "a $(nameof(typeof(φ)))"
function _on_the(self, φ, x)
    x = _of_values(x)
    φ isa StateField || _kind(φ) === _kind(x) || throw(ArgumentError("$(label(self.region, φ)) is a $(_kind(φ)) field, and what is stored in it is a $(_kind(x))"))
    _at_the_faces(φ) && return at_faces(self.region, x)
    of_faces(x) && throw(ArgumentError("$(label(self.region, φ)) holds values of the cells, and the formula stored in it is of the faces: take its `div`, `reconstruct` or `grad`"))
    x
end
_of_values(x) = x
_kind(x) = (v = value_like(x); v isa Number ? "scalar" : v isa StaticVector ? "vector" : "tensor")
_of_values(x::Union{Number,StaticVector{3}}) = uniform(x)
_at_the_faces(φ) = φ isa Union{FaceScalarField,FaceVectorField}
# the conditions that set the value of the cells beside them (a mixing-length wall function) act on every value stored
function _after_store!(r, φ)
    φ isa ScalarField || return nothing
    n = Simulate.registered_name(r, φ)
    bcs = isnothing(n) ? nothing : _own_conditions(r, n)
    bcs isa Tuple && any(Discretise.has_cell_value, bcs) && cell_values!(mesh(r), φ, refresh_reads!(r, bcs), r.clock.time)
    nothing
end
_own_conditions(r, n) = (b = Simulate.region_boundaries(r); b isa NamedTuple ? get(b, n, nothing) : nothing)

"""
    stored(x)

In a function marked [`@maths`](@ref): the formula `x` with its values kept in a field, for one read many times. It stays that of the present fields.
"""
function stored end
function apply(self, ::typeof(stored), x)
    x = _done(x)
    x isa Union{ScalarField,VectorField,TensorField,FaceScalarField,FaceVectorField} && return x
    r = self.region
    φ = _cached(() -> like(r, x), r, :stored, x)
    r.cache[(:formula, φ)] = x
    y = _at_the_faces(φ) ? at_faces(r, x) : x
    made_by!(() -> (φ .= y), r, φ, y; across=_at_the_faces(φ))
end
# a new field for the values of x
function like(r::Region, x)
    v, faces = value_like(x), of_faces(x)
    faces ? (v isa Number ? FaceScalarField(mesh(r)) : FaceVectorField(mesh(r))) :
        v isa Number ? ScalarField(mesh(r)) : v isa StaticVector ? VectorField(mesh(r)) : TensorField(mesh(r))
end
# similar(x): a field to store values of the kind of x in, one for each place of the code
fresh(self, x, place) = make_once(() -> like(self.region, _done(x)), self.cache, place)

_cached(make, r, key...) = pooled(make, r, key)
"""
    once(f, args...)

In a function marked [`@maths`](@ref): `f(args...)`, computed at the first call and kept (a table, a network, the workspace of a solver).
"""
function once end
keep_once(self, place, f, args...; kw...) = make_once(() -> f(args...; kw...), self.cache, place)

# NEW SECTION: reductions

for f ∈ (:maximum, :minimum)
    @eval function apply(self, ::typeof($f), φ, args...; kw...)
        φ isa Union{AbstractField,Broadcast.Broadcasted} || return $f(φ, args...; kw...)
        x = _reduced(self, φ, args...)
        RECORDING[] ? zero(value_like(x)) : $f(self.region, x, args...; kw...)
    end
end
for f ∈ (:volume_integral, :volume_average)
    @eval function apply(self, ::typeof($f), φ; kw...)
        x = _reduced(self, φ)
        RECORDING[] ? zero(value_like(x)) : $f(self.region, x; kw...)
    end
end
for f ∈ (:surface_integral, :surface_average)
    @eval function apply(self, ::typeof($f), φ, patch; kw...)
        x = _reduced(self, φ, patch)
        RECORDING[] ? zero(value_like(x)) : $f(self.region, x, patch; kw...)
    end
end
_reduced(self, φ, patch...) = (x = _of_values(_done(φ)); refresh_reads!(self.region, isempty(patch) ? x : at_faces(self.region, x)))

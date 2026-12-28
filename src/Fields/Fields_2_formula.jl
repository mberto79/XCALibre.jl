export @field

# NEW SECTION: a field given by a formula

"""
    @field formula

The field given by a formula of other fields, written as in `@.`: `@field ρ*(ν + νt)`, `@field p + ρ*(U⋅U)/2`. It is evaluated where it
is read (the coefficient of a term, an integral, a broadcast) and never stored. Numbers and static vectors are constants, taken
in the precision of the fields.

A monitor, which is written before the fields exist, names them: `@field(:p + :rho*(:U⋅:U)/2)`, `@field(:U ⋅ grad(:T))`.
"""
macro field(formula)
    :($_unstored.($(Broadcast.__dot__(esc(formula)))))
end
_unstored(x) = x
struct Unstored{B}
    expression::B
end
Broadcast.broadcasted(::typeof(_unstored), x) = Unstored(x)
Broadcast.materialize(u::Unstored) = _formula(u.expression)

# a field known by its name, in a formula written before the fields exist; `f(:φ)` may describe an object by name too (`grad(:T)`)
struct FieldName <: AbstractField
    name::Symbol
end
_described(f, name) = nothing

# the parts of a formula: the value of its k-th field, a constant, or a function of other parts
struct Slot{K} end
struct Term{F,A<:Tuple}
    f::F
    args::A
end
Adapt.@adapt_structure Term
@inline (t::Term)(x...) = _part(t, x)
@inline _part(::Slot{K}, x) where K = x[K]
@inline _part(c::Uniform, x) = c.value
@inline _part(::UniformType{T}, x) where T = T
@inline _part(t::Term, x) = t.f(_parts(t.args, x)...)
@inline _parts(args::Tuple, x) = (_part(first(args), x), _parts(Base.tail(args), x)...)
@inline _parts(::Tuple{}, x) = ()

_formula(name::Symbol) = _formula(Ref(name))
function _formula(expression)
    t, fields = _term((), expression)
    any(_named, fields) && return Pointwise(t, fields) # their precision is known once they are found
    T = @something(_first_precision(fields), _precision(expression), Some(nothing))
    t, fields = _term((), _in_precision(T, expression)) # before the constants among them are combined
    t isa Uniform && return uniform(_in_precision(T, t.value))
    _of_fields(t, fields, T)
end
# constants in the precision of the fields, else of the constant fields
_of_fields(::Slot, fields, T=nothing) = only(fields)
_of_fields(t, fields, T=_first_precision(fields)) = all(φ -> φ isa Union{ConstantScalar,ConstantVector}, fields) ? uniform(_in_precision(T, _in_precision(T, t)(map(φ -> φ[1], fields)...))) : Pointwise(_in_precision(T, t), fields)
_precision(φ) = _real(value_type(φ))
_real(T) = T
_real(::Type{<:Integer}) = nothing # an index or a flag has no precision to give
_precision(a::AbstractArray{<:StaticArray}) = eltype(eltype(a))
_precision(::Union{Number,StaticArray,Base.RefValue}) = nothing
_precision(bc::Broadcast.Broadcasted) = _first_precision(bc.args)
_first_precision(::Tuple{}) = nothing
_first_precision(xs::Tuple) = (T = _precision(first(xs)); isnothing(T) ? _first_precision(Base.tail(xs)) : T)
_named(φ) = φ isa FieldName
_named(p::Pointwise) = any(_named, p.fields)
# the fields a formula names, and the formula with `found(φ)` in their place
field_names(p::Pointwise) = Tuple(unique(n for φ ∈ p.fields if _named(φ) for n ∈ field_names(φ)))
field_names(φ::FieldName) = (φ.name,)
field_names(n::Symbol) = (n,)
field_names(x::Union{Tuple,AbstractVector}) = Tuple(n for y ∈ x for n ∈ field_names(y))
resolve(found, p::Pointwise) = _of_fields(p.f, map(φ -> _named(φ) ? found(φ) : φ, p.fields))

# the part of an expression, and the fields of the formula with those it adds, each once
function _term(fields, bc::Broadcast.Broadcasted)
    x = first(bc.args)
    d = x isa Base.RefValue{Symbol} ? _described(bc.f, x[]) : nothing
    isnothing(d) || return _term(fields, d)
    args, fields = _terms(fields, bc.args)
    (all(a -> a isa Union{Uniform,UniformType}, args) ? Uniform(bc.f(map(_constant, args)...)) : Term(_callable(bc.f), args)), fields
end
_term(fields, x::Union{Number,StaticArray}) = Uniform(x), fields
_term(fields, x::Base.RefValue) = Uniform(x[]), fields
_term(fields, x::Base.RefValue{Symbol}) = _term(fields, FieldName(x[]))
_term(fields, c::Union{ConstantScalar,ConstantVector}) = Uniform(c[1]), fields
function _term(fields, p::Pointwise)
    args, fields = _terms(fields, p.fields)
    _within(p.f, args), fields
end
# a formula with `args` for its fields: one tree, as a call inside a call is beyond the inference of Julia 1.10
_within(f, args) = Term(f, args)
_within(t::Term, args) = Term(t.f, map(a -> _within(a, args), t.args))
_within(::Slot{K}, args) where K = args[K]
_within(c::Union{Uniform,UniformType}, args) = c
function _term(fields, φ) # a field or an array
    k = findfirst(x -> x === φ, fields)
    isnothing(k) ? (Slot{length(fields) + 1}(), (fields..., φ)) : (Slot{k}(), fields)
end
_terms(fields, ::Tuple{}) = (), fields
function _terms(fields, xs::Tuple)
    t, fields = _term(fields, first(xs))
    ts, fields = _terms(fields, Base.tail(xs))
    (t, ts...), fields
end
_constant(c::Uniform) = c.value
_constant(::UniformType{T}) where T = T

_in_precision(T, x) = x
for X ∈ (Term, Uniform, AbstractFloat, StaticArray)
    @eval _in_precision(::Nothing, x::$X) = x
end
_in_precision(T, bc::Broadcast.Broadcasted) = Broadcast.Broadcasted(bc.style, bc.f, map(a -> _in_precision(T, a), bc.args), bc.axes)
_in_precision(T, t::Term) = Term(t.f, map(a -> _in_precision(T, a), t.args))
_in_precision(T, c::Uniform) = Uniform(_in_precision(T, c.value))
_in_precision(T, x::AbstractFloat) = oftype(plain(zero(T)), x) # a constant carries no derivative
_in_precision(T, x::StaticArray) = map(y -> _in_precision(T, y), x)

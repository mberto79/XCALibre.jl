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
Broadcast.broadcastable(u::Unstored) = u.expression # stored at once: `φ .= @field(...)`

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
# a formula inside a formula is always the smaller one, which Julia 1.10 does not see: it gives up the type of the value
VERSION < v"1.11" && for m ∈ (methods(_part)..., methods(_parts)..., methods(_values_at)..., which(getindex, Tuple{Formula,Integer}))
    m.recursion_relation = Returns(true)
end

const Untyped = Vector{Any} # parts of any type: what takes them compiles once
_formula(name::Symbol) = _formula(Ref(name))
# made once for each place that writes it, by a walk that is not compiled for each expression
Base.@nospecializeinfer function _formula(@nospecialize(expression))
    fields = Untyped()
    t = _term!(fields, nothing, expression)
    any(_named, fields) && return Formula(t, (fields...,)) # their precision is known once they are found
    T = @something(_first_precision(fields), _precision(expression), Some(nothing))
    t = _term!(empty!(fields), T, expression) # its constants in this precision before they are combined
    t isa Uniform && return uniform(_in_precision(T, t.value))
    _of_fields(t, (fields...,), T)
end
# constants in the precision of the fields, else of the constant fields
_of_fields(::Slot, fields, T=nothing) = only(fields)
_of_fields(t, fields, T=_first_precision(fields)) = all(φ -> φ isa Union{ConstantScalar,ConstantVector}, fields) ? uniform(_in_precision(T, _in_precision(T, t)(map(φ -> φ[1], fields)...))) : Formula(_in_precision(T, t), fields)
_precision(φ) = _real(value_type(φ))
_real(T) = T
_real(::Type{<:Integer}) = nothing # an index or a flag has no precision to give
_precision(a::AbstractArray{<:StaticArray}) = eltype(eltype(a))
_precision(::Union{Number,StaticArray,Base.RefValue}) = nothing
_precision(bc::Broadcast.Broadcasted) = _first_precision(bc.args)
_first_precision(::Tuple{}) = nothing
_first_precision(xs::Tuple) = (T = _precision(first(xs)); isnothing(T) ? _first_precision(Base.tail(xs)) : T)
_first_precision(xs::Untyped) = (for x ∈ xs; T = _precision(x); isnothing(T) || return T; end; nothing)
_named(φ) = φ isa FieldName
_named(p::Formula) = any(_named, p.fields)
# the fields a formula names, and the formula with `found(φ)` in their place
field_names(p::Formula) = Tuple(unique(n for φ ∈ p.fields if _named(φ) for n ∈ field_names(φ)))
field_names(φ::FieldName) = (φ.name,)
field_names(n::Symbol) = (n,)
field_names(x::Union{Tuple,AbstractVector}) = Tuple(n for y ∈ x for n ∈ field_names(y))
resolve(found, p::Formula) = _of_fields(p.f, map(φ -> _named(φ) ? found(φ) : φ, p.fields))

# the part of the formula an expression is, its constants in the precision T; `fields` takes the fields it adds, each once
Base.@nospecializeinfer function _term!(fields::Untyped, T, @nospecialize(x))
    x isa Broadcast.Broadcasted && return _call!(fields, T, getfield(x, :f), getfield(x, :args))
    x isa Union{Number,StaticArray} && return Uniform(_in_precision(T, x))
    x isa Union{ConstantScalar,ConstantVector} && return Uniform(x[1])
    x isa Base.RefValue && (x[] isa Symbol || return Uniform(x[]); x = FieldName(x[]))
    x isa Formula && return _within(x.f, _terms!(fields, T, x.fields))
    k = findfirst(φ -> φ === x, fields)
    isnothing(k) && (push!(fields, x); k = length(fields))
    Slot{k}()
end
Base.@nospecializeinfer function _call!(fields, T, @nospecialize(f), @nospecialize(args))
    x = first(args)
    d = x isa Base.RefValue{Symbol} ? _described(f, x[]) : nothing
    isnothing(d) || return _term!(fields, T, d)
    parts = _terms!(fields, T, args)
    all(a -> a isa Union{Uniform,UniformType}, parts) ? Uniform(f(map(_constant, parts)...)) : Term(_callable(f), (parts...,))
end
Base.@nospecializeinfer _terms!(fields, T, @nospecialize(xs)) = _each(k -> _term!(fields, T, getfield(xs, k)), nfields(xs))
_each(f, n) = (parts = Untyped(undef, n); for k ∈ 1:n parts[k] = f(k) end; parts)
# a formula with `args` for its fields: one tree, as a call inside a call is beyond the inference of Julia 1.10
Base.@nospecializeinfer _within(@nospecialize(t), args::Untyped) = t isa Term ? Term(t.f, (_each(k -> _within(getfield(t.args, k), args), nfields(t.args))...,)) :
    t isa Slot ? args[_index(t)] : t isa Union{Uniform,UniformType} ? t : Term(t, (args...,))
_index(::Slot{K}) where K = K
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

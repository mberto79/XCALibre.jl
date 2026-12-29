# NEW SECTION: field broadcast

# `@. U = Hv - rD*∇p` runs as one pass over the indices of the destination; vector fields are
# read and written as SVectors, tensor fields as SMatrices; a static vector is one value for every index
struct FieldStyle <: Broadcast.BroadcastStyle end

Base.BroadcastStyle(::Type{<:AbstractField}) = FieldStyle()
Base.BroadcastStyle(::FieldStyle, ::Broadcast.AbstractArrayStyle) = FieldStyle()
Base.broadcastable(f::AbstractField) = f

Broadcast.materialize!(dest::AbstractField, bc::Broadcast.Broadcasted) = _field_broadcast!(dest, bc)
Broadcast.materialize!(dest::AbstractField, x) = _field_broadcast!(dest, Broadcast.broadcasted(identity, x))
# an array of one value for each index of the fields
Broadcast.materialize!(dest::DenseArray, bc::Broadcast.Broadcasted{FieldStyle}) = _field_broadcast!(dest, bc)
Broadcast.materialize!(dest::DenseArray, x::AbstractField) = _field_broadcast!(dest, Broadcast.broadcasted(identity, x))

function _field_broadcast!(dest, bc0)
    bc = _like(_precision(dest), _unref(bc0)) # its constants in the precision of the result, as those of @field
    _args_backend(dest, _leaves(bc))
    _check_lengths(length(dest), bc)
    foreach_cell(dest) do i
        @inbounds dest[i] = _bceval(bc, i)
    end
    wrote!(dest; ghosts=ghosts_current(bc))
    dest
end

# a Ref-wrapped argument (a constant vector, the function and Val of a literal power x^2) as one value for every index,
# immutable so a kernel captures it
struct Uniform{T}
    value::T
end
Adapt.@adapt_structure Uniform
# a type argument (`convert.(Float32, φ)`) as a field-free struct: a `Type` field is not isbits
struct UniformType{T} end
@inline (::UniformType{T})(x...) where T = T(x...)
_callable(f) = f
_callable(::Type{T}) where T = UniformType{T}()
Uniform(::Type{T}) where T = UniformType{T}()
_unref(bc::Broadcast.Broadcasted) = Broadcast.Broadcasted(bc.style, _callable(bc.f), map(_unref, bc.args), bc.axes)
_unref(x::Base.RefValue) = Uniform(x[])
_unref(x::StaticArray) = Uniform(x)
_unref(x) = its_values(x)
# the values of a bound object read in a broadcast; a formula keeps the object, which knows its mesh
its_values(x) = x
_like(::Type{T}, bc) where T<:Real = _in_precision(T, bc)
_like(::Nothing, bc) = bc
# the arguments of a broadcast as nested tuples
_leaves(bc::Broadcast.Broadcasted) = map(_leaves, bc.args)
_leaves(x) = x

@inline _bceval(x::Number, i) = x
@inline _bceval(x::Uniform, i) = x.value
@inline _bceval(::UniformType{T}, i) where T = T
@inline _bceval(bc::Broadcast.Broadcasted, i) = bc.f(_bcargs(bc.args, i)...)
@inline _bceval(x, i) = @inbounds x[i]
@inline _bcargs(args::Tuple, i) = (_bceval(first(args), i), _bcargs(Base.tail(args), i)...)
@inline _bcargs(::Tuple{}, i) = ()

# whether the ghost cells of what is read hold the values of their owners
ghosts_current(x) = (t = track(x); isnothing(t) || t.ghosts)
ghosts_current(bc::Broadcast.Broadcasted) = all(ghosts_current, bc.args)
ghosts_current(p::Formula) = all(ghosts_current, p.fields)
ghosts_current(W::StateField) = all(ghosts_current, values(W.fields))
# an operation at the faces gives the ghost cells of what it reads their owners' values (a divergence fills owned cells only)
read_ghosts!(mesh, φ::AbstractField) = ghosts_current(φ) || exchange!(mesh, φ)
read_ghosts!(mesh, p::Formula) = foreach(a -> read_ghosts!(mesh, a), p.fields)
read_ghosts!(mesh, xs::Tuple) = foreach(x -> read_ghosts!(mesh, x), xs)
read_ghosts!(mesh, x) = nothing

_check_lengths(n, x::Union{Number,Uniform,UniformType}) = nothing
_check_lengths(n, x::Union{ConstantScalar,ConstantVector}) = nothing
_check_lengths(n, bc::Broadcast.Broadcasted) = foreach(a -> _check_lengths(n, a), bc.args)
_check_lengths(n, x) = length(x) == n ||
    throw(DimensionMismatch("field broadcast over $n entries meets an argument of length $(length(x))"))

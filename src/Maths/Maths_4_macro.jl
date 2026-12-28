# NEW SECTION: storing

_done(x) = x
_done(bc::Broadcast.Broadcasted) = _formula(bc)
# the last formula made at one place of the code: made again only for other fields or constants
mutable struct Memo
    from::Any
    formula::Any
end
_done(x, memo) = x
function _done(bc::Broadcast.Broadcasted, memo::Memo)
    memo.from === bc && return memo.formula
    memo.formula = _formula(bc)
    memo.from = bc
    memo.formula
end

function store!(r::Region, φ::AbstractField, x)
    RECORDING[] && return φ
    x = _on_faces(φ) ? at_faces(r, _stored_value(x)) : _stored_value(x)
    refresh_reads!(x)
    φ .= x
    φ
end
store!(r::Region, c, x) = throw(ArgumentError("a parameter is not assigned to: give the new quantity a name of its own"))
_stored_value(x) = x
_stored_value(x::Number) = ConstantScalar(x)
_on_faces(φ) = φ isa Union{FaceScalarField,FaceVectorField}

# NEW SECTION: loops

struct LoopBody{G,R}
    g::G
    reads::R
end
Adapt.adapt_structure(to, b::LoopBody) = LoopBody(adapt(to, b.g), map(x -> adapt(to, x), b.reads))
@inline (b::LoopBody)(i) = b.g(i, b.reads...)

# the loop over cells or faces that stores what `g` gives in the fields `dests`, new ones for `nothing`
function loop!(r::Region, where, names, dests, g, reads)
    reads = where === :faces ? map(x -> at_faces(r, _done(x)), reads) : map(_done, reads)
    body = LoopBody(g, reads)
    out = _loop_fields(r, where, names, dests, body)
    RECORDING[] && return out
    foreach(refresh_reads!, reads)
    _run_loop!(body, out)
    foreach(wrote!, out)
    out
end
function _loop_fields(r, where, names, dests, body)
    all(!isnothing, dests) && return dests
    T = Base.promote_op(body, Int)
    isconcretetype(T) || throw(ArgumentError("the types of $(join(names, ", ")) in this loop are not inferred: $T"))
    map(ntuple(identity, length(names))) do k
        isnothing(dests[k]) || return dests[k]
        _cached(() -> _new_field(mesh(r), Val(where), fieldtype(T, k)), r, :loop, where, names[k])
    end
end
_new_field(m, ::Val{:cells}, ::Type{<:Number}) = ScalarField(m)
_new_field(m, ::Val{:cells}, ::Type{<:SVector}) = VectorField(m)
_new_field(m, ::Val{:cells}, ::Type{<:SMatrix}) = TensorField(m)
_new_field(m, ::Val{:faces}, ::Type{<:Number}) = FaceScalarField(m)
_new_field(m, ::Val{:faces}, ::Type{<:SVector}) = FaceVectorField(m)
function _run_loop!(body::B, out::O) where {B,O}
    foreach_cell(first(out)) do i
        @inbounds _put!(out, i, body(i))
    end
end
@inline _put!(::Tuple{}, i, ::Tuple{}) = nothing
@inline _put!(out::Tuple, i, v::Tuple) = (first(out)[i] = first(v); _put!(Base.tail(out), i, Base.tail(v)))

# NEW SECTION: the names of a signature

# the position: of a cell, or of a face where it is read there
struct Centre{C,F} <: AbstractVectorField
    cells::C
    faces::F
end
Adapt.adapt_structure(to, x::Centre) = adapt(to, x.cells)
Base.getindex(x::Centre, i::Integer) = x.cells[i]
Base.length(x::Centre) = length(x.cells)
Fields.root(::Centre) = nothing
Fields.value_type(x::Centre) = eltype(eltype(x.cells))
visit(f, ::Centre, timed) = nothing
at_faces(r, x::Centre) = Centre(x.faces, x.faces)
@inline named(self, ::Val{S}) where S = _named(self, getfield(self, :region), Val(S))
@inline function _named(self, r, ::Val{S}) where S
    S === :Δt && return value_type(mesh(r))(r.clock.dt)
    hasproperty(self, S) && return getproperty(self, S)
    hasfield(typeof(self.params), S) && return getfield(self.params, S)
    haskey(r.fields, S) && return r.fields[S]
    φ = Simulate.lookup(r, S)
    isnothing(φ) || return φ
    S === :centre && return Centre(mesh(r).cells.centre, mesh(r).faces.centre)
    S ∈ (:normal, :area) && return getproperty(mesh(r).faces, S)
    S === :nut && return ConstantScalar(zero(value_type(mesh(r)))) # a laminar flow
    for m ∈ (r.models.flow, r.models.material)
        hasfield(typeof(params(m)), S) && return getfield(params(m), S)
    end
    throw(ArgumentError("nothing here is named $S: it is no field of the region, part of the solver or parameter"))
end

"""
    define!(f, region, self)

The first reading of `f(self)`: every equation, operator and old level it names is made, and nothing is computed.
"""
function define!(f, r::Region, self)
    CLOCK[], REGION[] = r.clock, r
    with(() -> f(self), RECORDING => true)
    nothing
end

# a definition may not take the name of a field: the field would keep its old values
_check_new(r, name) = RECORDING[] && !isnothing(Simulate.lookup(r, name)) &&
    throw(ArgumentError("`$name = ...` would only define a formula, as `$name` is a field missing from the signature: add it there to store into it"))

# NEW SECTION: the macro

macro maths(ex)
    ex isa Expr && ex.head === :function || error("@maths marks a function")
    sig, body = ex.args
    first_arg = sig.args[2]
    first_arg isa Expr && first_arg.head === :(::) || error("the first argument of @maths is `(; names...)::Bound{<:Mine}`")
    names, T = Symbol[_plain(n) for n ∈ first_arg.args[1].args[1].args], first_arg.args[2]
    self, r = :self, gensym(:region)
    head = Expr(:block, :($r = getfield($self, :region)), (:($n = $(named)($self, $(Val(n)))) for n ∈ names)...)
    esc(Expr(:function, Expr(:call, sig.args[1], :($self::$T), sig.args[3:end]...), Expr(:block, head, _statement(body, r, names))))
end
_plain(n::Symbol) = n

const _UPDATES = Dict(:+= => :+, :-= => :-, :*= => :*, :/= => :/)
_statement(x, r, names) = x
function _statement(ex::Expr, r, names)
    s(x) = _statement(x, r, names)
    ex.head === :block && return Expr(:block, map(s, ex.args)...)
    ex.head ∈ (:for, :while, :if, :elseif) && return Expr(ex.head, ex.args[1], map(s, ex.args[2:end])...)
    if ex.head === :macrocall
        ex.args[1] === Symbol("@cells") && return _loop(ex.args[end-1], ex.args[end], r, names, :cells)
        ex.args[1] === Symbol("@faces") && return _loop(ex.args[end-1], ex.args[end], r, names, :faces)
        return ex
    end
    haskey(_UPDATES, ex.head) && return s(Expr(:(=), ex.args[1], Expr(:call, _UPDATES[ex.head], ex.args...)))
    if ex.head === :(=)
        lhs, rhs = ex.args[1], :($(_done)($(_lazy(ex.args[2], r)), $(Memo(nothing, nothing))))
        lhs isa Symbol && lhs ∈ names && return :($(store!)($r, $lhs, $rhs))
        return lhs isa Symbol ? Expr(:block, :($(_check_new)($r, $(QuoteNode(lhs)))), Expr(:(=), lhs, rhs)) : Expr(:(=), lhs, rhs)
    end
    ex.head === :call ? _command(ex, r) : ex
end

# a call by itself: a framework operation, else a function that is not run in the first reading
function _command(ex, r)
    f = ex.args[1]
    f ∈ (:solve!, :advance!) && return _lazy(ex, r)
    :($(RECORDING)[] || ($(_all_current!)($r); $ex))
end
_all_current!(r) = foreach(φ -> (m = maker(φ); isnothing(m) || current!(m)), values(r.fields))

# the value of an expression as a formula of what it names
_lazy(x, r) = x
function _lazy(ex::Expr, r)
    ex.head === :$ && return ex.args[1]
    ex.head === :tuple && return Expr(:tuple, map(a -> _lazy(a, r), ex.args)...)
    ex.head === Symbol("'") && return :($(apply)($r, adjoint, $(_argument_of(ex.args[1], r))))
    ex.head === :call || return ex
    f, args = ex.args[1], ex.args[2:end]
    kw = filter(a -> a isa Expr && a.head ∈ (:kw, :parameters), args)
    kws = Any[]
    for k ∈ kw, e ∈ (k.head === :parameters ? k.args : [k])
        push!(kws, e isa Expr ? Expr(:kw, e.args[1], _argument_of(e.args[2], r)) : Expr(:kw, e, e))
    end
    plain = filter(a -> !(a isa Expr && a.head ∈ (:kw, :parameters)), args)
    Expr(:call, apply, Expr(:parameters, kws...), r, f, map(a -> _argument_of(a, r, f), plain)...)
end
# the operators read whole formulas; arithmetic takes the parts of one
const _ARITHMETIC = (:+, :-, :*, :/, :^, :⋅)
_argument_of(x, r, f=nothing) = x
_argument_of(ex::Expr, r, f=nothing) = f ∈ _ARITHMETIC ? _lazy(ex, r) : :($(_done)($(_lazy(ex, r)), $(Memo(nothing, nothing))))

# `@cells i begin ... end`: what stands in brackets is read outside the loop, `name[i] = ...` stored by it
function _loop(i, body, r, names, where)
    reads, outer, stored, lines, constants = Any[], Any[], Symbol[], Any[], Any[]
    function inside(x)
        x isa AbstractFloat && (c = gensym(:c); push!(constants, :($c = $(value_type)($(mesh)($r))($x))); return c)
        x isa Expr || return x
        if x.head === :ref && length(x.args) == 2 && x.args[2] === i
            x.args[1] ∈ stored && return Symbol(x.args[1], :_at)
            k = findfirst(==(x.args[1]), reads)
            isnothing(k) && (push!(reads, x.args[1]); push!(outer, gensym(:read)); k = length(reads))
            return Expr(:ref, outer[k], i)
        end
        x.head === :. && return x
        Expr(x.head, (x.head === :call ? (x.args[1], map(inside, x.args[2:end])...) : map(inside, x.args))...)
    end
    for line ∈ (body.head === :block ? body.args : [body])
        line isa Expr || (push!(lines, line); continue)
        if line.head === :(=) && line.args[1] isa Expr && line.args[1].head === :ref
            name, value = line.args[1].args[1], inside(line.args[2])
            push!(stored, name); push!(lines, :($(Symbol(name, :_at)) = $value))
        else
            push!(lines, line.head === :(=) ? Expr(:(=), line.args[1], inside(line.args[2])) : inside(line))
        end
    end
    g = Expr(:->, Expr(:tuple, i, outer...), Expr(:block, lines..., Expr(:tuple, (Symbol(n, :_at) for n ∈ stored)...)))
    dests = Expr(:tuple, (n ∈ names ? n : nothing for n ∈ stored)...)
    values = Expr(:tuple, (_argument_of(x, r) for x ∈ reads)...)
    out = Expr(:tuple, stored...)
    call = Expr(:let, Expr(:block, constants...), :($(loop!)($r, $(QuoteNode(where)), $(Tuple(stored)), $dests, $g, $values)))
    :($out = $call)
end

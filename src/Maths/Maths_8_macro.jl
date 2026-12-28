export @maths, @cells, @faces

# NEW SECTION: the macro

"""
    @maths function update!((; k, U, nut, sigma)::MyModel)
        ...
    end

A function of a model, algorithm or monitor written as its maths. The signature names what it uses: its fields and parameters, any field of the region, `Δt`, `time`, and the
geometry `centre`, `volume` of the cells and `centre`, `normal`, `area`, `delta` of the faces.

- `S = 2*magsqr(symm(grad(U)))` names a formula: that of the present fields wherever it is read, as in a book.
- `nut .= k/omega` stores its values in a field.
- `solve!(Time(k) + Divergence(phif, k) - Laplacian(nu + nut, k) == P - ε)` solves an equation as it is written.
- `f.(k, omega)` applies a function of numbers of your own at each point; arithmetic and the usual functions need no dot.

`self` is the bound component. A formula is current whenever it is read: nothing is refreshed or ordered by hand. What is expensive is kept and made again only when what
it reads changed. For what a formula does not say (several results from one pass) there are the loops [`@cells`](@ref) and [`@faces`](@ref).
"""
macro maths(ex)
    ex isa Expr && ex.head ∈ (:function, :(=)) && ex.args[1] isa Expr || error("@maths marks a function")
    sig, body = ex.args
    params = nothing
    sig.head === :where && ((sig, params) = (sig.args[1], sig.args[2:end]))
    sig.head === :call || error("@maths marks a function with a name")
    f, args = sig.args[1], sig.args[2:end]
    options = !isempty(args) && args[1] isa Expr && args[1].head === :parameters ? [popfirst!(args)] : []
    isempty(args) && error("a function marked @maths takes a component")
    own = popfirst!(args)
    own isa Expr && own.head === :(::) && length(own.args) == 2 && own.args[1] isa Expr && own.args[1].head === :tuple ||
        error("the first argument of a function marked @maths is `(; names...)::MyComponent`")
    names = Symbol[_plain_name(n) for n ∈ (isempty(own.args[1].args) ? [] : own.args[1].args[1].args)]
    T = own.args[2]
    self = :self
    unpacked = (:($n = $(value_of)($self, $(Val(n)))) for n ∈ names if n !== :self)
    head = Expr(:call, f, options..., :($self::$(ModelFramework.Bound){<:$T}), args...)
    isnothing(params) || (head = Expr(:where, head, params...))
    C = Context(self, names)
    esc(quote
        Base.@__doc__ $(Expr(:function, head, Expr(:block, __source__, unpacked..., _statement(body, C, true))))
        push!($SIGNATURES, ($f, $(isnothing(params) ? T : Expr(:where, T, params...)), $(Tuple(names))))
        $f
    end)
end
_plain_name(n::Symbol) = n
_plain_name(n) = error("a name of the signature stands alone, `(; k, omega)::MyModel`: got `$n`")
struct Context
    self::Symbol
    names::Vector{Symbol}
end
_place() = QuoteNode(gensym(:place))

const _STORES = Dict(:.+= => :+, :.-= => :-, :.*= => :*, :./= => :/)
const _UPDATES = Dict(:+= => :+, :-= => :-, :*= => :*, :/= => :/)
_statement(x, C, last=false) = _value(x, C)
# `last`: whether its value is that of the function
function _statement(ex::Expr, C, last=false)
    s(x) = _statement(x, C)
    h = ex.head
    h === :block && return Expr(:block, map(s, ex.args[1:end-1])..., _statement(ex.args[end], C, last))
    h ∈ (:for, :let) && return Expr(h, ex.args[1], s(ex.args[2]))
    # the first reading goes once through a loop whose condition is of values
    h === :while && return Expr(:while, :($(RECORDING)[] ? (_first && (_first = false; true)) : $(ex.args[1])), s(ex.args[2])) |> w -> Expr(:let, :(_first = true), Expr(:block, w))
    h ∈ (:if, :elseif) && return Expr(h, _plain(ex.args[1]), map(x -> _statement(x, C, last), ex.args[2:end])...)
    h ∈ (:&&, :||) && return Expr(h, _plain(ex.args[1]), s(ex.args[2]))
    h === :return && return Expr(:return, map(x -> _value(x, C), ex.args)...)
    h === :local && return Expr(:local, map(s, ex.args)...)
    if h === :macrocall
        ex.args[1] ∈ (Symbol("@cells"), Symbol("@faces")) && return _loop(ex.args[3:end], ex.args[1] === Symbol("@cells") ? :cells : :faces, C)
        return ex
    end
    haskey(_STORES, h) && return s(Expr(:.=, ex.args[1], Expr(:call, _STORES[h], ex.args...)))
    haskey(_UPDATES, h) && return s(Expr(:(=), ex.args[1], Expr(:call, _UPDATES[h], ex.args...)))
    h === :.= && return :($(store!)($(C.self), $(ex.args[1]), $(_finished(ex.args[2], C))))
    h === :(=) && return _assignment(ex.args..., C)
    h === :do && return _command(ex.args[1], C, Expr(:->, ex.args[2].args[1], s(ex.args[2].args[2])))
    h === :call && !(last && _gives_a_value(ex.args[1])) && return _command(ex, C)
    _finished(ex, C)
end
_gives_a_value(f) = !endswith(string(f), '!')

function _assignment(lhs, rhs, C)
    lhs isa Symbol && lhs ∈ C.names && error("`$lhs = ...`: `$lhs` is given in the signature. To store into the field write `$lhs .= ...`; name a formula with another name")
    rhs isa Expr && rhs.head === :call && rhs.args[1] === :similar && return Expr(:(=), lhs, :($(fresh)($(C.self), $(_value(rhs.args[2], C)), $(_place()))))
    y = Expr(:(=), lhs, _finished(rhs, C))
    lhs isa Symbol ? Expr(:block, :($(check_new)($(C.self), $(QuoteNode(lhs)))), y) : y
end

# a call by itself: an operator of the framework or another function marked @maths, read in the first reading too; any other function is not run then
function _command(ex, C, between=nothing)
    f, args, kws = _parts_of(ex, C)
    f === :once && return Expr(:call, keep_once, Expr(:parameters, kws...), C.self, _place(), args...)
    isnothing(between) || pushfirst!(args, between)
    call = Expr(:call, command, Expr(:parameters, kws...), C.self, f, args...)
    f ∈ (:solve!, :advance!, :relax!, :integrate!, :solve_with_pressure!, :newton!) && return Expr(:call, apply, Expr(:parameters, kws...), C.self, f, args...)
    call
end
# what a function of its own reads is current when it is called, and the fields it is given may have been written
function command(self, f::F, args...; kw...) where F
    ours = _reads_on(f)
    RECORDING[] && return ours ? (f(args...; kw...); nothing) : nothing
    all_current!(self.region)
    ours && return f(args...; kw...)
    foreach(x -> x isa AbstractField && refresh_reads!(self.region, x), args)
    y = f(args...; kw...)
    foreach(x -> x isa AbstractField && isnothing(maker(x)) && wrote!(x; ghosts=false), args)
    y
end
_reads_on(f) = any(((g, _, _),) -> g === f, SIGNATURES)
# the fields of the region that are made from others, current for a function that reads them as they are
all_current!(r) = foreach(φ -> current!(maker(φ)), values(r.fields))

# NEW SECTION: the values of expressions

_finished(x, C) = _value(x, C)
_finished(x::Expr, C) = x.head ∈ (:call, :., :comparison, Symbol("'")) ? :($(_done)($(C.self), $(_value(x, C)), $(_place()))) : _value(x, C)

# a condition is plain Julia, with or without its `$`
_plain(x) = x isa Expr && x.head === :$ ? x.args[1] : x

# an expression as a formula of what it names
_value(x, C) = x
function _value(ex::Expr, C)
    h = ex.head
    v(x) = _value(x, C)
    h === :$ && return ex.args[1] # plain Julia
    h === :tuple && return Expr(:tuple, map(x -> x isa Expr && x.head === :parameters ? Expr(:parameters, map(y -> _pair(y, C), x.args)...) : _pair(x, C), ex.args)...)
    h === Symbol("'") && return :($(apply)($(C.self), adjoint, $(v(ex.args[1]))))
    h === :if && return Expr(:if, _plain(ex.args[1]), map(x -> _finished(x, C), ex.args[2:end])...)
    h === :block && return Expr(:block, map(v, ex.args)...)
    h === :comparison && return _comparison(ex, C)
    if h === :. && length(ex.args) == 2 && ex.args[2] isa Expr && ex.args[2].head === :tuple # f.(args...)
        return Expr(:call, dotted, C.self, v(ex.args[1]), map(v, ex.args[2].args)...)
    end
    h === :call || return ex
    f, args, kws = _parts_of(ex, C)
    f === :once && return Expr(:call, keep_once, Expr(:parameters, kws...), C.self, _place(), args...)
    f === :similar && return :($(fresh)($(C.self), $(args...), $(_place())))
    Expr(:call, apply, Expr(:parameters, kws...), C.self, f, args...)
end
_pair(x, C) = x isa Expr && x.head ∈ (:kw, :(=)) ? Expr(x.head, x.args[1], _finished(x.args[2], C)) : _finished(x, C)
# a function, its arguments and its keywords, an operator written with a dot as without
function _parts_of(ex, C)
    f = ex.args[1]
    f isa Symbol && length(String(f)) > 1 && startswith(String(f), '.') && !startswith(String(f), "..") && (f = Symbol(String(f)[nextind(String(f), 1):end]))
    args, kws = [], []
    for a ∈ ex.args[2:end]
        if a isa Expr && a.head ∈ (:kw, :parameters)
            for e ∈ (a.head === :parameters ? a.args : [a])
                push!(kws, e isa Symbol ? Expr(:kw, e, e) : e isa Expr && e.head === :kw ? Expr(:kw, e.args[1], _finished(e.args[2], C)) : e)
            end
        else
            push!(args, _is_arithmetic(f) ? _value(a, C) : _finished(a, C))
        end
    end
    f, args, kws
end
# arithmetic takes the parts of a formula, an operator the whole of it
_is_arithmetic(f) = f ∈ (:+, :-, :*, :/, :^, :⋅, :×, :<, :>, :≤, :≥, :<=, :>=, :&, :|, :!, :max, :min, :sqrt, :abs, :norm)
function _comparison(ex, C)
    parts = [Expr(:call, ex.args[k+1], ex.args[k], ex.args[k+2]) for k ∈ 1:2:length(ex.args)-2]
    _value(foldl((a, b) -> Expr(:call, :&, a, b), parts), C)
end

# NEW SECTION: loops in the macro

function _loop(args, where, C)
    index, body = args[1], args[end]
    patch = nothing
    index isa Expr && index.head === :call && index.args[1] ∈ (:∈, :in) && ((index, patch) = index.args[2:3])
    index isa Symbol || error("a loop is `@cells i begin ... end` or `@faces f ∈ patch begin ... end`")
    reads, outer, constants = [], [], []
    stored, summed = Symbol[], Symbol[]
    _collect_stores!(stored, summed, body, index, Set{Symbol}())
    firsts = _always_set(body, index)
    added = Dict(s => gensym(s) for s ∈ summed) # the part of a sum at an index
    at(n) = Symbol(n, :_at)
    function read!(x)
        k = findfirst(==(x), reads)
        isnothing(k) && (push!(reads, x); push!(outer, gensym(:read)); k = length(reads))
        Expr(:ref, outer[k], index)
    end
    function inside(x)
        x isa AbstractFloat && (c = gensym(:c); push!(constants, :($c = $(value_type)($(mesh)($(C.self).region))($x))); return c)
        x isa Symbol && return get(added, x, x)
        x isa Expr || return x
        h = x.head
        if h === :ref && length(x.args) == 2 && x.args[2] === index
            return x.args[1] ∈ stored ? at(x.args[1]) : read!(x.args[1])
        end
        haskey(_UPDATES, h) && return inside(Expr(:(=), x.args[1], Expr(:call, _UPDATES[h], x.args...)))
        h === :. && !(x.args[2] isa Expr && x.args[2].head === :tuple) && return x
        h === :call ? Expr(:call, x.args[1], map(inside, x.args[2:end])...) : h === :(=) ? Expr(:(=), _is_ref(x.args[1], index) ? at(x.args[1].args[1]) : inside(x.args[1]), inside(x.args[2])) :
            Expr(h, map(inside, x.args)...)
    end
    kept = [n for n ∈ stored if n ∉ firsts] # those whose value before is read
    begins = [:($(at(n)) = $(read!(n))) for n ∈ kept]
    before = gensym.(summed)
    zeros = [:($(added[s]) = zero($(b))) for (s, b) ∈ zip(summed, before)]
    lines = inside(body)
    g = Expr(:->, Expr(:tuple, index, outer...), Expr(:block, begins..., zeros..., lines, Expr(:tuple, Expr(:tuple, map(at, stored)...), Expr(:tuple, (added[s] for s ∈ summed)...))))
    where === :cells && !isnothing(patch) && error("a loop over a patch is of its faces: `@faces f ∈ $patch`")
    call = Expr(:let, Expr(:block, constants..., (:($b = $s) for (s, b) ∈ zip(summed, before))...),
        :($(loop!)($(C.self), $(Val(where)), $patch, $(Tuple(stored)), $(Expr(:tuple, stored...)), $(Expr(:tuple, before...)), $g, $(Expr(:tuple, map(x -> _finished(x, C), reads)...)))))
    isempty(summed) ? Expr(:block, call, nothing) : Expr(:(=), Expr(:tuple, summed...), call)
end
_is_ref(x, index) = x isa Expr && x.head === :ref && length(x.args) == 2 && x.args[2] === index && x.args[1] isa Symbol
# the fields a loop stores in, and the numbers it adds to: names from outside updated by += or -=
function _collect_stores!(stored, summed, x, index, inner)
    x isa Expr || return
    if x.head === :(=) || haskey(_UPDATES, x.head)
        lhs = x.args[1]
        _is_ref(lhs, index) && lhs.args[1] ∉ stored && push!(stored, lhs.args[1])
        x.head === :(=) && lhs isa Symbol && push!(inner, lhs)
        x.head ∈ (:+=, :-=) && lhs isa Symbol && lhs ∉ inner && lhs ∉ summed && push!(summed, lhs)
    end
    x.head === :for && x.args[1] isa Expr && push!(inner, x.args[1].args[1])
    foreach(a -> _collect_stores!(stored, summed, a, index, inner), x.args)
end
# the fields stored by the first statement that names them, whatever the values
function _always_set(body, index)
    set, seen = Symbol[], Symbol[]
    for line ∈ (body isa Expr && body.head === :block ? body.args : [body])
        line isa Expr || continue
        if line.head === :(=) && _is_ref(line.args[1], index)
            n = line.args[1].args[1]
            _names_of!(seen, line.args[2], index)
            n ∈ seen || push!(set, n)
        else
            _names_of!(seen, line, index)
        end
    end
    set
end
_names_of!(seen, x, index) = x isa Expr && (_is_ref(x, index) && push!(seen, x.args[1]); foreach(a -> _names_of!(seen, a, index), x.args))

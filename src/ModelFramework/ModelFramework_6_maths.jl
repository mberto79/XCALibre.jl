export @maths, names_read, unwrapped

# NEW SECTION: functions written as their maths

# what a function marked @maths takes; untyped, or whatever reads them compiles for each
struct Signature
    f::Any
    takes::Any
    names::Vector{Symbol}
    of_a_place::Bool
end
# one method for each function, so that those of a package compiled by itself are kept
function signature end
signatures() = Signature[signature(m.sig.parameters[2].instance) for m ∈ methods(signature)]
component_type(s::Signature) = component_type(s.takes)
component_type(S) = Base.unwrap_unionall(S).parameters[1] |> T -> Base.rewrap_unionall(T, S)

unwrapped(m) = m
unwrapped(w::AbstractModifier) = unwrapped(w.model)
"""
    names_read(T)

The names in the signatures of the functions marked [`@maths`](@ref) of the component type `T`.
"""
names_read(T::Type) = Tuple(unique!(Symbol[n for s ∈ signatures() if T <: component_type(s) for n ∈ s.names]))

# functions of one place: the names of their signatures stand for the values there, and their bodies are plain Julia
const OF_A_PLACE = (:boundary_law, :cell_source, :cell_constraint, :cell_value, :prepare!, :sent, :coupled_flux, :flux_scale, :implicit_exchange)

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
it reads changed. For what a formula does not say (several results from one pass) there are the loops [`@cells`](@ref XCALibre.Maths.@cells) and [`@faces`](@ref XCALibre.Maths.@faces).
"""
macro maths(ex)
    ex isa Expr && ex.head ∈ (:function, :(=)) && ex.args[1] isa Expr || error("@maths marks a function")
    sig, body = ex.args
    params = []
    sig.head === :where && ((sig, params) = (sig.args[1], sig.args[2:end]))
    sig.head === :call || error("@maths marks a function with a name")
    f, args = sig.args[1], sig.args[2:end]
    options = !isempty(args) && args[1] isa Expr && args[1].head === :parameters ? [popfirst!(args)] : []
    isempty(args) && error("a function marked @maths takes a component")
    names, T = _component(popfirst!(args))
    under(x) = isempty(params) ? x : Expr(:where, x, params...)
    s = (; f, args, options, names, T, under, body)
    place = _name_of(f) ∈ OF_A_PLACE || _last_name(args) === :here
    head, body = place ? of_a_place(s) : of_fields(s)
    id = Val(Symbol(__module__, :_, hash((f, T, map(_type_of, args), params)))) # an edited method replaces its names
    esc(quote
        Base.@__doc__ $(Expr(:function, under(head), Expr(:block, __source__, body.args...)))
        let s = $(GlobalRef(@__MODULE__, :Signature))($f, $(under(:(Tuple{$T,$(map(_type_of, args)...)}))), $(names), $place) # as it is now: its module may lose the names
            $(GlobalRef(@__MODULE__, :signature))(::$(typeof(id))) = s
        end
        $f
    end)
end
# `(; names...)::T`, or `::T` where it names nothing
function _component(x)
    x isa Expr && x.head === :(::) || error("the first argument of a function marked @maths is `(; names...)::MyComponent`")
    length(x.args) == 1 && return Symbol[], x.args[1]
    x.args[1] isa Expr && x.args[1].head === :tuple || error("the first argument of a function marked @maths is `(; names...)::MyComponent`")
    Symbol[_plain_name(n) for n ∈ (isempty(x.args[1].args) ? [] : x.args[1].args[1].args)], x.args[2]
end
_plain_name(n::Symbol) = n
_plain_name(n) = error("a name of the signature stands alone, `(; k, omega)::MyModel`: got `$n`")
_name_of(f::Symbol) = f
_name_of(f) = f isa Expr && f.head === :. ? f.args[end].value : nothing
_last_name(args) = isempty(args) ? nothing : (a = last(args); a isa Expr && a.head === :(::) ? first(a.args) : a)
_type_of(x) = :Any
_type_of(x::Expr) = x.head === :(::) ? last(x.args) : x.head === :kw ? _type_of(x.args[1]) : x.head === :... ? :(Vararg{Any}) : :Any
# the head and the body of a function of whole fields (Maths) and of one place (Discretise)
function of_fields end
function of_a_place end

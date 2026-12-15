
"""
    CONVENTION_RULES

The coding rules [`check_conventions`](@ref) checks, as `rule = message`.
"""
const CONVENTION_RULES = (
    abstractfloat_bound = "type bound `<:AbstractFloat`: use `<:Real` so dual numbers and other value types fit",
    generated = "`@generated` function: write a plain method (or recursion over a tuple) instead",
    hardware_argument = "`config`, `backend` or `workgroup` argument: take fields and let `launch!` pick the backend",
    mesh_read = "`x.mesh` or `(; mesh) = x` read: reach the mesh through a bound object or the region",
    hardware_unpack = "`(; backend, workgroup)` unpack: use `launch!`, `foreach_cell` or `foreach_face`",
    raw_launch = "`_sized`, `_setup`, `_dynamic_setup` or `xcal_foreach` call: use `launch!`, `foreach_cell` or `foreach_face`",
    untyped_lookup = "untyped container (`Dict()`, `Any` element type): give the key and value types",
    nested_index = "`@index` inside an expression or assigned into an array: bind it alone (`i = @index(Global)`); KernelAbstractions below 0.9.45 rejects the rest",
)

const _HARDWARE_NAMES = (:config, :backend, :workgroup)
const _RAW_LAUNCHES = (:_sized, :_setup, :_dynamic_setup, :xcal_foreach)

"""
    check_conventions(path) -> Dict(rule => [(file, line), ...])

Checks a `.jl` file, or every `.jl` file under a directory, against the coding rules in
[`CONVENTION_RULES`](@ref). XCALibre's CI runs it on `src/` with a budget per rule that may only go down.
"""
function check_conventions(path::AbstractString)
    hits = Dict(rule => Tuple{String,Int}[] for rule ∈ keys(CONVENTION_RULES))
    files = isdir(path) ?
        [joinpath(d, f) for (d, _, fs) ∈ walkdir(path) for f ∈ fs if endswith(f, ".jl")] : [path]
    for file ∈ sort(files)
        # the launch layer itself defines the old idioms it replaces
        launch_layer = occursin(joinpath("src", "Multithread"), file)
        # old call forms and today's user API live here on purpose until 0.8.0
        old_forms = endswith(file, joinpath("src", "deprecations.jl")) || endswith(file, joinpath("src", "legacy_api.jl"))
        ex = Meta.parseall(read(file, String); filename=file)
        signatures = IdDict{Expr,Nothing}() # a definition's own signature is not a call
        _walk(ex, 0) do e, line
            haskey(signatures, e) && return
            if e.head ∈ (:function, :(=)) && length(e.args) == 2
                call = _signature_call(e.args[1])
                isnothing(call) || (signatures[call] = nothing)
            end
            rule = _rule(e, launch_layer)
            isnothing(rule) || old_forms || push!(hits[rule], (file, line))
        end
    end
    hits
end

function _walk(f, ex, line)
    ex isa Expr || return line
    f(ex, line)
    for a ∈ ex.args
        a isa LineNumberNode ? (line = a.line) : _walk(f, a, line)
    end
    line
end

function _rule(e::Expr, launch_layer)
    e.head === :<: && last(e.args) === :AbstractFloat && return :abstractfloat_bound
    e.head === :macrocall && e.args[1] === Symbol("@generated") && return :generated
    if e.head ∈ (:function, :(=)) && length(e.args) == 2
        call = _signature_call(e.args[1])
        !isnothing(call) && any(∈(_HARDWARE_NAMES), _argnames(call.args[2:end])) && return :hardware_argument
        lhs = e.args[1]
        e.head === :(=) && lhs isa Expr && lhs.head === :tuple && !isempty(lhs.args) &&
            lhs.args[1] isa Expr && lhs.args[1].head === :parameters &&
            any(∈((:backend, :workgroup)), _argnames(lhs.args[1].args)) && return :hardware_unpack
        e.head === :(=) && lhs isa Expr && lhs.head === :tuple && !isempty(lhs.args) &&
            lhs.args[1] isa Expr && lhs.args[1].head === :parameters &&
            :mesh ∈ _argnames(lhs.args[1].args) && return :mesh_read
    end
    if e.head === :call
        !launch_layer && e.args[1] ∈ _RAW_LAUNCHES && return :raw_launch
        e.args[1] === :Dict && length(e.args) == 1 && return :untyped_lookup
    end
    e.head === :. && length(e.args) == 2 && e.args[2] == QuoteNode(:mesh) && return :mesh_read
    e.head === :curly && e.args[1] ∈ (:Dict, :Vector, :Array) && :Any ∈ e.args[2:end] && return :untyped_lookup
    e.head === :ref && e.args[1] === :Any && return :untyped_lookup
    any(_is_index, e.args) && !_index_bound_alone(e) && return :nested_index
    nothing
end

_is_index(a) = a isa Expr && a.head === :macrocall && a.args[1] === Symbol("@index")
_index_bound_alone(e) = e.head === :(=) && _is_index(e.args[2]) &&
    (e.args[1] isa Symbol || e.args[1] isa Expr && e.args[1].head === :tuple && all(a -> a isa Symbol, e.args[1].args))

# the call inside a definition's left side, or nothing when the left side is not a call
function _signature_call(lhs)
    while lhs isa Expr && lhs.head ∈ (:where, :(::))
        lhs = lhs.args[1]
    end
    lhs isa Expr && lhs.head === :call ? lhs : nothing
end

_argnames(args) = reduce(vcat, map(_argname, args); init=Symbol[])
_argname(a::Symbol) = [a]
function _argname(a::Expr)
    a.head ∈ (:kw, :(::), :..., :(=)) && return _argname(a.args[1])
    a.head === :parameters && return _argnames(a.args)
    Symbol[]
end
_argname(a) = Symbol[]

# NEW SECTION: user sources bound to the equation of their field

# the user sources of `name` as the assembly reads them, and the gradients they bound that the equation refreshes
function bind_sources(region, name, phi, bindings, N)
    srcs = user_sources(region, name)
    isempty(srcs) && return ((), ())
    b = something(bindings, Bindings(region))
    bound = filter(!isnothing, map(s -> bind_source(s, region, b, phi, N), srcs))
    (map(first, bound), Tuple(g for x ∈ bound for g ∈ last(x)))
end
bind_sources(::Nothing, name, phi, bindings, N) = ((), ())

# N: the solved components of the unknown φ
bind_source(f::Function, region, b, φ, N) = (PointSource{N}(FunctionSource(f), (; centre=region_mesh(region).cells.centre)), ())
function bind_source(s::AbstractSource, region, b, φ, N)
    data, grads = source_data(s, region, b)
    (PointSource{N}(s, data), grads)
end
function bind_source(s::AbstractFieldSource, region, b, φ, N)
    data, grads = source_data(s, region, b)
    (FieldSource(s, zero(φ), data), grads)
end
bind_source(s::AbstractSourceTerm, region, b, φ, N) = (s, ())
bind_source(s, region, b, φ, N) = throw(ArgumentError("$(typeof(s)) in `sources`: a source is a function `(x, t) -> Su`, " *
    "a pointwise `AbstractSource` or an `AbstractFieldSource` (see ?AbstractSource)"))

# the dependencies of `s` by local name, and the gradients among them no other reader refreshes
function source_data(s, region, b)
    deps = reads(s)
    found = map(d -> dependency(d, region, b, s), deps)
    data = map(first, found)
    (map(_kernel_data, data), Tuple(g for (g, new) ∈ found if new))
end
_kernel_data(g::Grad) = g.result
_kernel_data(x) = x

# a dependency resolved on the region: (value, whether the reader refreshes it)
function dependency(n::Union{Symbol,Lagged}, region, b, reader)
    f = lookup(region, registry_name(n))
    isnothing(f) && throw(ArgumentError("$(nameof(typeof(reader))) reads `$(registry_name(n))`, which the region " *
        "lacks; it has " * join(keys(region.fields), ", ")))
    (f, false)
end
function dependency(d::GradDescription{Symbol}, region, b, reader)
    haskey(region.fields, d.field) || throw(ArgumentError("$(nameof(typeof(reader))) reads grad(:$(d.field)), " *
        "and `$(d.field)` is no cell field of the region; it has " * join(keys(region.fields), ", ")))
    g = grad(region.fields[d.field]; d.limited)
    new = isnothing(_find(b, g))
    (bind!(b, g), new)
end

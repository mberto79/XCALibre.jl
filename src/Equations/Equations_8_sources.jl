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
    (map(first, found), Tuple(g for (g, new) ∈ found if new))
end

# a dependency resolved on the region: (value, whether the reader refreshes it)
function dependency(n::Union{Symbol,Lagged}, region, b, reader)
    f = lookup(region, registry_name(n))
    isnothing(f) && throw(ArgumentError("$(nameof(typeof(reader))) reads `$(registry_name(n))`, which the region " *
        "lacks; it has " * join(keys(region.fields), ", ")))
    (f, false)
end
# the gradient its owner binds and refreshes (an algorithm's), else one of the reader's own, which it refreshes
function dependency(d::GradDescription{Symbol}, region, b, reader)
    φ = get(region.fields, d.field, nothing)
    φ isa Union{ScalarField,VectorField} || throw(ArgumentError("$(nameof(typeof(reader))) reads grad(:$(d.field)), " *
        "and `$(d.field)` is no cell field of the region; its cell fields are " *
        join((n for (n, f) ∈ pairs(region.fields) if f isa Union{ScalarField,VectorField}), ", ")))
    g = grad(φ; d.limited)
    found = _find(b, g)
    isnothing(found) ? (bound_grad(b, g), true) : (found, false)
end

# NEW SECTION: sources of a field solved outside an Equation

# the user sources of a scalar solved by an operation of its own (the volume fraction under MULES), evaluated by
# coefficients! into the cell fields Su and Sp
struct FieldSources{S,G,F}
    sources::S
    gradients::G
    Su::F
    Sp::F
end
function field_sources(region, name, φ::AbstractScalarField)
    srcs, grads = bind_sources(region, name, φ, nothing, 1)
    isempty(srcs) ? nothing : FieldSources(srcs, grads, zero(φ), zero(φ))
end
coefficients!(s::FieldSources, clock) = (foreach(grad!, s.gradients); source_coefficients!(s.Su, s.Sp, s.sources, clock))
coefficients!(::Nothing, clock) = nothing

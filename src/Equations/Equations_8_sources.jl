# NEW SECTION: user sources bound to the equation of their field

# the user sources of `name` as the assembly reads them, and the gradients they bound that the equation refreshes
function bind_sources(region, name, phi, bindings, N)
    srcs = user_sources(region, name)
    isempty(srcs) && return ((), ())
    b = something(bindings, Bindings(region))
    owner = field_owner(region.models, name)
    bound = filter(!isnothing, map(s -> bind_source(s, region, b, phi, N, owner), srcs))
    (map(first, bound), Tuple(unique(objectid, (g for x ∈ bound for g ∈ last(x)))))
end
bind_sources(::Nothing, name, phi, bindings, N) = ((), ())

# N: the solved components of the unknown φ; owner: the model that owns φ, whose scope names what a source reads
bind_source(f::Function, region, b, φ, N, owner) = (PointSource{N}(FunctionSource(f), (; centre=region_mesh(region).cells.centre)), ())
function bind_source(s::AbstractSource, region, b, φ, N, owner)
    data, grads = source_data(s, region, b, owner)
    src, groups = bind_group(s, region)
    (PointSource{N}(src, data, groups), grads)
end
function bind_source(s::AbstractFieldSource, region, b, φ, N, owner)
    data, grads = source_data(s, region, b, owner)
    src, groups = bind_group(s, region)
    (FieldSource(src, zero(φ), data, groups), grads)
end

# a source with a `group` field acts in that cell group only: the name becomes the group index, as a BC's patch, and
# the source reads the cell-to-group array of the mesh
function bind_group(s, region)
    hasproperty(s, :group) && s.group isa Symbol || return (s, nothing)
    mesh = region_mesh(region)
    Int <: fieldtype(Base.typename(typeof(s)).wrapper, :group) || throw(ArgumentError("$(nameof(typeof(s))) declares " *
        "`group::$(fieldtype(typeof(s), :group))`; give `group` a type parameter, which becomes the group index at bind " *
        "(see ?AbstractSource)"))
    (@set(s.group = cellgroup_index(mesh, s.group)), mesh.cell_group)
end
bind_source(s::AbstractSourceTerm, region, b, φ, N, owner) = (s, ())
bind_source(s, region, b, φ, N, owner) = throw(ArgumentError("$(typeof(s)) in `sources`: a source is a function `(x, t) -> Su`, " *
    "a pointwise `AbstractSource` or an `AbstractFieldSource` (see ?AbstractSource)"))

# the dependencies of `s` by local name with the cell centres `centre`, and the gradients among them no other reader
# refreshes
function source_data(s, region, b, owner)
    found = map(d -> dependency(scoped_name(owner, d), region, b, s), reads(s))
    (merge(map(first, found), (; centre=region_mesh(region).cells.centre)), Tuple(g for (g, new) ∈ found if new))
end

scoped_name(owner, d::GradDescription{Symbol}) = GradDescription(scoped_name(owner, d.field), d.limited, d.buffer)
_scoped(s::Scoped, d::GradDescription{Symbol}) = GradDescription(_scoped(s, d.field), d.limited, d.buffer)

# a dependency resolved on the region: (value, whether the reader refreshes it)
function dependency(n::Union{Symbol,Lagged}, region, b, reader)
    f = lookup(region, registry_name(n))
    isnothing(f) && throw(ArgumentError("$(nameof(typeof(reader))) reads `$(registry_name(n))`, which the region " *
        "lacks; it has " * join(keys(region.fields), ", ")))
    (f, false)
end
# the gradient its owner binds and refreshes (an algorithm's), else the one its readers share, each refreshing it before
# it reads (correct whatever their order)
function dependency(d::GradDescription{Symbol}, region, b, reader)
    φ = get(region.fields, d.field, nothing)
    φ isa Union{ScalarField,VectorField} || throw(ArgumentError("$(nameof(typeof(reader))) reads grad(:$(d.field)), " *
        "and `$(d.field)` is no cell field of the region; its cell fields are " *
        join((n for (n, f) ∈ pairs(region.fields) if f isa Union{ScalarField,VectorField}), ", ")))
    g = grad(φ; d.limited)
    found = _find(b, g)
    isnothing(found) || return (found, false)
    (get!(() -> bound_grad(b, g), b.bound, (:reader, _key(b, g)...)), true)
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

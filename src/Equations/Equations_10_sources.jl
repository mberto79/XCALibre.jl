export LinearSource

# NEW SECTION: user sources bound to the equation of their field

"""
    LinearSource(Su, Sp; group=nothing)

The source `Su + Sp φ` in the equation of `φ`, per unit volume, `Sp ≤ 0` solved with it: each a number or a formula of the names of fields and of
the cell geometry (`:centre`, `:volume`), [`@field`](@ref). `group`: a cell group it acts in. A formula alone is a source that is not solved with `φ`.

# Example
    # a porous plug (Darcy and Forchheimer), and a heater that switches off as it warms
    sources = (U = LinearSource(0, @field(-(:nu/1e-8 + 0.5e4*norm(:U))); group=:plug), T = @field(1e4*(:T < 350)))
"""
struct LinearSource{U,P,G} <: AbstractSource
    Su::U
    Sp::P
    group::G
end
LinearSource(Su, Sp; group=nothing) = LinearSource(Su, Sp, group)
ModelFramework.dependencies((; Su, Sp)::LinearSource) = (; Su, Sp)
@inline ModelFramework.source(::LinearSource, cell, data, step) = (data.Su[cell], data.Sp[cell])
function bind_source(s::LinearSource, region, b, φ, N, owner)
    data, grads = source_data(s, region, b, owner)
    _check_rank(φ, data.Su)
    src, groups = bind_group(LinearSource(nothing, nothing, s.group), region) # its formulas are in `data`
    (PointSource{N}(src, data, groups), grads)
end
bind_source(formula::Pointwise, region, b, φ, N, owner) = bind_source(LinearSource(formula, 0), region, b, φ, N, owner)
bind_source(c::Union{ConstantScalar,ConstantVector}, region, b, φ, N, owner) = bind_source(c[1], region, b, φ, N, owner)
ModelFramework._scoped_source(s, equation, x::LinearSource) = LinearSource(scoped_name(s, x.Su), scoped_name(s, x.Sp), x.group)
# a vector equation takes a vector source, or none
function _check_rank(φ, Su)
    s, vector = value_like(Su), φ isa AbstractVectorField
    vector == (s isa StaticVector) || vector && Su isa ConstantScalar && iszero(Su[1]) || throw(ArgumentError(
        "the source of a $(vector ? "vector" : "scalar") has $(s isa Number ? "scalar" : "vector") values"))
end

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
bind_source(c::Union{Number,NTuple{3,Number},StaticVector{3}}, region, b, φ, N, owner) = (_uniform_source(φ, Source(c), region_mesh(region)), ())
_uniform_source(φ, s, mesh) = in_precision(float_type(mesh), s)
_uniform_source(φ::AbstractScalarField, s::Source{<:ConstantVector}, mesh) = throw(ArgumentError("a source of a scalar is a number, got the vector $(s.field[1])"))
_uniform_source(φ::AbstractVectorField, s::Source{<:ConstantScalar}, mesh) = throw(ArgumentError("a source of a vector is a vector, got the number $(s.field[1])"))
bind_source(s, region, b, φ, N, owner) = throw(ArgumentError("$(typeof(s)) in `sources`: a source is a number or a vector, a formula `@field(...)`, a function `(x, t) -> Su`, " *
    "a pointwise `AbstractSource` or an `AbstractFieldSource` (see ?AbstractSource)"))

# the dependencies of `s` by local name with the cell centres `centre`, and the gradients among them, which its reader refreshes
function source_data(s, region, b, owner)
    found = map(d -> dependency(scoped_name(owner, d), region, b, s), reads(s))
    (merge(found, (; centre=region_mesh(region).cells.centre)), Tuple(g for d ∈ found for g ∈ _reads(d)))
end

_reads(d) = ()
_reads(∇::Grad) = (∇,)
_reads(q::Quantity) = q.reads
scoped_name(owner, x::Number) = x
scoped_name(owner, p::Pointwise) = Pointwise(p.f, map(φ -> scoped_name(owner, φ), p.fields))
scoped_name(owner, φ::FieldName) = FieldName(scoped_name(owner, φ.name))
scoped_name(owner, φ::AbstractField) = φ
scoped_name(owner, d::GradDescription{Symbol}) = GradDescription(scoped_name(owner, d.field), d.limited, d.buffer)
_scoped(s::Scoped, d::GradDescription{Symbol}) = GradDescription(_scoped(s, d.field), d.limited, d.buffer)

# a dependency resolved on the region
dependency(x::Union{Number,StaticVector,NTuple{3,Number},ConstantScalar,ConstantVector}, region, b, reader) = uniform(x)
dependency(p::Pointwise, region, b, reader) = named(p, region, reader)
function dependency(n::Union{Symbol,Lagged}, region, b, reader)
    f = lookup(region, registry_name(n))
    isnothing(f) && throw(ArgumentError("$(nameof(typeof(reader))) reads `$(registry_name(n))`, which the region " *
        "lacks; it has " * join(keys(region.fields), ", ")))
    f
end
# the gradient an algorithm or a model bound, else one its readers share; each reader refreshes it (`refresh!`)
function dependency(d::GradDescription{Symbol}, region, b, reader)
    φ = get(region.fields, d.field, nothing)
    φ isa Union{ScalarField,VectorField} || throw(ArgumentError("$(nameof(typeof(reader))) reads grad(:$(d.field)), " *
        "and `$(d.field)` is no cell field of the region; its cell fields are " *
        join((n for (n, f) ∈ pairs(region.fields) if f isa Union{ScalarField,VectorField}), ", ")))
    g = grad(φ; d.limited)
    @something(_find(b, g), get!(() -> bound_grad(b, g), b.cache, (:reader, _key(b, g)...)))
end

# NEW SECTION: sources that no equation reads

# the user sources named after a quantity that is no unknown (the pressure at an interface), evaluated by coefficients! into
# the cell fields Su and Sp
struct FieldSources{S,G,F,R}
    sources::S
    gradients::G
    Su::F
    Sp::F
    region::R
end
function field_sources(region, name, φ::AbstractScalarField)
    srcs, grads = bind_sources(region, name, φ, nothing, 1)
    isempty(srcs) ? nothing : FieldSources(srcs, grads, zero(φ), zero(φ), region)
end
function coefficients!((; sources, gradients, Su, Sp, region)::FieldSources)
    foreach(refresh!, gradients)
    source_coefficients!(Su, Sp, sources, region.clock)
    exchange!(region, (Su, Sp))
end

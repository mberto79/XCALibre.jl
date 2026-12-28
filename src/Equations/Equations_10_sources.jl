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
function bind_source(s::LinearSource, region, φ, N, owner)
    data = source_data(s, region, owner)
    _check_rank(φ, data.Su)
    src, groups = bind_group(LinearSource(nothing, nothing, s.group), region) # its formulas are in `data`
    PointSource{N}(src, data, groups)
end
bind_source(formula::Pointwise, region, φ, N, owner) = bind_source(LinearSource(formula, 0), region, φ, N, owner)
bind_source(c::Union{ConstantScalar,ConstantVector}, region, φ, N, owner) = bind_source(c[1], region, φ, N, owner)
ModelFramework._scoped_source(s, equation, x::LinearSource) = LinearSource(scoped_name(s, x.Su), scoped_name(s, x.Sp), x.group)
# a vector equation takes a vector source, or none
function _check_rank(φ, Su)
    s, vector = value_like(Su), φ isa AbstractVectorField
    vector == (s isa StaticVector) || vector && Su isa ConstantScalar && iszero(Su[1]) || throw(ArgumentError(
        "the source of a $(vector ? "vector" : "scalar") has $(s isa Number ? "scalar" : "vector") values"))
end

# the user sources of `name` as the assembly reads them
function bind_sources(region, name, φ, N)
    owner = field_owner(region.models, name)
    Tuple(filter(!isnothing, map(s -> bind_source(s, region, φ, N, owner), user_sources(region, name))))
end
bind_sources(::Nothing, name, φ, N) = ()

# N: the solved components of the unknown φ; owner: the model that owns φ, whose scope names what a source reads
bind_source(f::Function, region, φ, N, owner) = PointSource{N}(FunctionSource(f), (; centre=region_mesh(region).cells.centre))
function bind_source(s::AbstractSource, region, φ, N, owner)
    data = source_data(s, region, owner)
    src, groups = bind_group(s, region)
    PointSource{N}(src, data, groups)
end
function bind_source(s::AbstractFieldSource, region, φ, N, owner)
    data = source_data(s, region, owner)
    src, groups = bind_group(s, region)
    FieldSource(src, zero(φ), data, groups)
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
bind_source(s::AbstractSourceTerm, region, φ, N, owner) = s
bind_source(c::Union{Number,NTuple{3,Number},StaticVector{3}}, region, φ, N, owner) = _uniform_source(φ, Source(c), region_mesh(region))
_uniform_source(φ, s, mesh) = in_precision(float_type(mesh), s)
_uniform_source(φ::AbstractScalarField, s::Source{<:ConstantVector}, mesh) = throw(ArgumentError("a source of a scalar is a number, got the vector $(s.field[1])"))
_uniform_source(φ::AbstractVectorField, s::Source{<:ConstantScalar}, mesh) = throw(ArgumentError("a source of a vector is a vector, got the number $(s.field[1])"))
bind_source(s, region, φ, N, owner) = throw(ArgumentError("$(typeof(s)) in `sources`: a source is a number or a vector, a formula `@field(...)`, a function `(x, t) -> Su`, " *
    "a pointwise `AbstractSource` or an `AbstractFieldSource` (see ?AbstractSource)"))

# what `s` reads by local name, with the cell centres `centre`
source_data(s, region, owner) = merge(map(d -> _read_of(region, scoped_name(owner, d), s), reads(s)), (; centre=region_mesh(region).cells.centre))
_read_of(region, x::Union{Number,StaticVector,NTuple{3,Number},ConstantScalar,ConstantVector}, reader) = uniform(x)
_read_of(region, x, reader) = quantity_of(region, x)
_read_of(region, n::Symbol, reader) = @something(lookup(region, n), throw(ArgumentError("$(nameof(typeof(reader))) reads `$n`, which the region lacks; " *
    "it has $(join(keys(region.fields), ", "))")))
scoped_name(owner, x::Number) = x
scoped_name(owner, p::Pointwise) = Pointwise(p.f, map(φ -> scoped_name(owner, φ), p.fields))
scoped_name(owner, φ::FieldName) = FieldName(scoped_name(owner, φ.name))
scoped_name(owner, φ::AbstractField) = φ
scoped_name(owner, d::GradDescription{Symbol}) = GradDescription(scoped_name(owner, d.field), d.limited)
_scoped(s::Scoped, d::GradDescription{Symbol}) = GradDescription(_scoped(s, d.field), d.limited)

# NEW SECTION: sources that no equation reads

# the user sources named after a quantity that is no unknown (the pressure at an interface), evaluated by coefficients! into
# the cell fields Su and Sp
struct FieldSources{S,F,R}
    sources::S
    Su::F
    Sp::F
    region::R
end
function field_sources(region, name, φ::AbstractScalarField)
    sources = bind_sources(region, name, φ, 1)
    isempty(sources) ? nothing : FieldSources(sources, zero(φ), zero(φ), region)
end
function coefficients!((; sources, Su, Sp, region)::FieldSources)
    source_coefficients!(Su, Sp, sources, region.clock)
    exchange!(region, (Su, Sp))
end

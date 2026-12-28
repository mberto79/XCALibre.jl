# NEW SECTION: sources as the assembly reads them

# a pointwise source with its dependencies resolved to kernel views; N the solved components of a vector unknown;
# `groups` the cell-to-group array when the source acts on one cell group, else nothing
struct PointSource{N,S,D,G}
    src::S
    data::D
    groups::G
end
PointSource{N}(src::S, data::D, groups::G=nothing) where {N,S,D,G} = PointSource{N,S,D,G}(src, data, groups)
Adapt.adapt_structure(to, s::PointSource{N}) where N = PointSource{N}(adapt(to, s.src), adapt(to, s.data), adapt(to, s.groups))

# whether cell i is in the group of a source (its `group` the group index after bind); everywhere without one
@inline in_group(src, ::Nothing, i) = true
Base.@propagate_inbounds in_group(src, groups, i) = in_cellgroup(groups, i, src.group)

# the implicit coefficient of a vector unknown on its solved components: on a 2D mesh z is not solved, so its
# coefficient stays out of the diagonal x and y share
@inline solved_part(::Val, D) = D
@inline solved_part(::Val{2}, d::SVector{3}) = SVector(d[1], d[2], zero(eltype(d)))
@inline solved_part(::Val{2}, D::SMatrix{3,3}) = setindex(D, zero(eltype(D)), 3, 3)

# the coefficient field of an Si term of a vector unknown on N solved components
struct SolvedPart{N,F}
    field::F
end
SolvedPart{N}(f::F) where {N,F} = SolvedPart{N,F}(f)
Adapt.adapt_structure(to, c::SolvedPart{N}) where N = SolvedPart{N}(adapt(to, c.field))
Base.@propagate_inbounds Base.getindex(c::SolvedPart{N}, i) where N = solved_part(Val(N), c.field[i])

# a user source reaches the kernel with its fields adapted, as a boundary condition
Adapt.adapt_structure(to, s::AbstractSource) = _adapt_fields(to, s)

# a function `(x, t) -> Su` of the cell centre and time
struct FunctionSource{F}
    f::F
end
Adapt.@adapt_structure FunctionSource
@inline source(s::FunctionSource, cell, data, step) = (s.f(data.centre[cell], step.time), zero(step.time))

# a field source with the cell field it fills, its dependencies and the cell-to-group array (or nothing)
struct FieldSource{S,F,D,G}
    src::S
    field::F
    data::D
    groups::G
end
Adapt.@adapt_structure FieldSource
FieldSource(src, field, data) = FieldSource(src, field, data, nothing)

# the sources of one assembly: a source term lowered to Source, a field source to the Source of its field
assembly_source(s::AbstractSourceTerm) = Source(source_field(s), s.sign)
assembly_source(s::FieldSource) = Source(s.field, 1)
assembly_source(s::PointSource) = s

# field sources fill their fields before assembly
update_sources!(sources::Tuple, clock) = foreach(s -> _update_source!(s, clock), sources)
function _update_source!(s::FieldSource, clock)
    ModelFramework.update!(s.src, s.field, s.data, clock)
    isnothing(s.groups) || foreach(c -> (@. c.values *= s.groups == s.src.group), Fields.parts(s.field))
    nothing
end
_update_source!(s, clock) = nothing

# (diagonal, right-hand side) of a source in cell i, integrated over the cell; `nothing`: no diagonal part
Base.@propagate_inbounds source_terms(s::Source, phi, cells, i, step) = (nothing, s.sign*s.field[i]*cells.volume[i])
Base.@propagate_inbounds function source_terms(s::PointSource{N}, phi, cells, i, step) where N
    V = cells.volume[i]
    Su, Sp = map(c -> _in_precision(eltype(phi[i]), c), coefficients(s, i, step)) # a Float64 literal stays out of Float32 assembly
    D, rest = implicit_source(solved_part(Val(N), -Sp*V), phi, i)
    (D, Su*V .+ rest)
end

@inline _in_precision(T, c::Number) = T(c)
@inline _in_precision(T, c) = T.(c)

# (Su, Sp) per unit volume of a source in cell i, zero outside its group (where it is evaluated but not checked); the
# Sp ≤ 0 check is not a bounds check, so @inbounds keeps it
Base.@propagate_inbounds coefficients(s::Source, i, step) = (s.sign*s.field[i], zero(step.time))
Base.@propagate_inbounds function coefficients(s::PointSource, i, step)
    Su, Sp = source(s.src, i, s.data, step)
    in_group(s.src, s.groups, i) || return (zero(Su), zero(Sp))
    all(≤(zero(eltype(Sp))), diag_part(Sp)) || positive_sp()
    (Su, Sp)
end

# Su and Sp of the sources of a scalar in every cell, for a scalar no equation solves
function source_coefficients!(Su, Sp, sources::Tuple, clock)
    update_sources!(sources, clock)
    srcs, step, su, sp = map(assembly_source, sources), StepData(clock), Su.values, Sp.values
    foreach_cell(Su) do i
        su[i], sp[i] = _coefficients_fold(srcs, zero(eltype(su)), zero(eltype(sp)), i, step)
    end
end
@inline _coefficients_fold(::Tuple{}, Su, Sp, i, step) = (Su, Sp)
@inline function _coefficients_fold(srcs::Tuple{Any,Vararg}, Su::F, Sp::F, i, step) where F
    su, sp = coefficients(first(srcs), i, step)
    _coefficients_fold(Base.tail(srcs), Su + F(su), Sp + F(sp), i, step)
end

# a constant exception: a kernel on a GPU can throw it
@noinline positive_sp() = throw(ArgumentError("a source returned Sp > 0: a stable source has Sp ≤ 0 (see ?AbstractSource)"))

@inline diag_part(Sp::Number) = (Sp,)
@inline diag_part(Sp::SVector) = Sp
@inline diag_part(Sp::SMatrix) = diag(Sp)

Base.@propagate_inbounds _sources!(sources, phi, cells, i, step, B) = _sources_fold(sources, nothing, B, phi, cells, i, step)
@inline _sources_fold(::Tuple{}, AC, B, args...) = (AC, B)
Base.@propagate_inbounds function _sources_fold(sources::Tuple{Any,Vararg}, AC, B, phi, cells, i, step)
    ac, b = source_terms(first(sources), phi, cells, i, step)
    _sources_fold(Base.tail(sources), _add_diagonal(AC, ac), _add_source(B, b, eltype(B)), phi, cells, i, step)
end
@inline _add_diagonal(A, ::Nothing) = A
@inline _add_diagonal(::Nothing, a) = a
@inline _add_diagonal(::Nothing, ::Nothing) = nothing
@inline _add_diagonal(A, a) = A + a

# the diagonal with the sources' part, in the matrix float type
@inline _with_diagonal(ac, ::Nothing) = ac
@inline _with_diagonal(ac::F, a) where F = ac + F(a)

export Production

"""
    Production(rho, field)
    Production(field)

The production of a transported quantity per unit mass (`Pk` of the k equation), the source `rho field`: a wall function
sets `field` in its cells before each assembly.
"""
struct Production{R,F,S} <: AbstractSourceTerm
    rho::R
    field::F
    sign::S
end
Adapt.@adapt_structure Production
Production(rho, f) = Production(rho, f, 1)
Production(f) = Production(ConstantScalar(one(value_type(f))), f)
source_field(s::Production) = @field s.rho*s.field

# NEW SECTION: sources as the assembly reads them

# the source Su + Sp φ of the equation of φ, a formula each; N the solved components of a vector unknown, `name` that of the source; `groups` the cell-to-group
# array where it acts in the cell group `group` alone, else nothing
struct PointSource{N,name,U,P,I,G}
    Su::U
    Sp::P
    group::I
    groups::G
end
PointSource{N,name}(Su::U, Sp::P, group::I=nothing, groups::G=nothing) where {N,name,U,P,I,G} = PointSource{N,name,U,P,I,G}(Su, Sp, group, groups)
Adapt.adapt_structure(to, s::PointSource{N,name}) where {N,name} = PointSource{N,name}(adapt(to, s.Su), adapt(to, s.Sp), s.group, adapt(to, s.groups))

@inline in_group(s, i) = _in_group(s.groups, s.group, i)
@inline _in_group(::Nothing, group, i) = true
Base.@propagate_inbounds _in_group(groups, group, i) = in_cellgroup(groups, i, group)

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

# the sources of one assembly: a source term lowered to Source
assembly_source(s::AbstractSourceTerm) = Source(source_field(s), s.sign)
assembly_source(s::PointSource) = s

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
    Su, Sp = s.Su[i], s.Sp[i]
    in_group(s, i) || return (zero(Su), zero(Sp))
    all(≤(zero(eltype(Sp))), diag_part(Sp)) || positive_sp()
    (Su, Sp)
end

# Su and Sp of the sources of a scalar in every cell, for a scalar no equation solves
function source_coefficients!(Su, Sp, sources::Tuple, clock)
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

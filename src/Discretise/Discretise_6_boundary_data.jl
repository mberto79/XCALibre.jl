export check_bc, other_side, on_patch, prepare!, face_array, patch_data, bind_data, cell_source, cell_constraint, cell_value

# NEW SECTION: the contract of a boundary condition

"""
    check_bc(bc)

Checks the required part of the boundary-condition contract, as bind does: a field `patch` (the patch name,
swapped at bind for the patch) and a law, `@maths boundary_law((; ...)::MyBC) = response`, unless `connects(bc)`. Optional, with documented
defaults: a field `value` (in the element type of its field after `specialise`), `fields(bc, patch)`,
`prepare!`, `begin_step!`, `checkpoint_state`, `restore_state!`, `cell_source`, `cell_constraint`, `cell_value`,
`kernel_view`, `face_value`, `normal_gradient` and `share` overrides, and the traits `impermeable`, `iswall`,
`carries_shear`, `connects`, `fixes_value`, `gives_value`, `leaves_value`, `outflow`, `out_of_plane`, `foam_patch_type`. Template: `docs/templates/bc_template.jl`.
"""
function check_bc(bc::AbstractBoundary)
    B = typeof(bc)
    hasfield(B, :patch) || throw(ArgumentError("$(nameof(B)) has no field `patch`: a boundary condition is " *
        "`struct $(nameof(B)){P,V} <: AbstractBoundary; patch::P; value::V; end` (docs/templates/bc_template.jl)"))
    # a law may dispatch on the value type, which specialise sets after bind
    connects(bc) || !isempty(methods(boundary_law, Tuple{Base.typename(B).wrapper,Any})) || throw(MissingMethodError(:boundary_law, B,
        "Define `@maths boundary_law((; names...)::$(nameof(B))) = response`, a response (`Value`, `Gradient`, " *
        "`Mixed`, `DiffusiveFlux`, `Tangential` or `LaggedValue`); see docs/templates/bc_template.jl."))
    nothing
end

contract(::Type{<:AbstractBoundary}) = (required=(boundary_law,), optional=(fields, prepare!, begin_step!,
    checkpoint_state, restore_state!, cell_source, cell_constraint, cell_value, kernel_view, specialise, face_value,
    normal_gradient, share, impermeable, iswall, carries_shear, connects, fixes_value, gives_value, leaves_value, outflow, out_of_plane, foam_patch_type))

# per-cell sums and counts shared by the cell hooks of one field's BCs
struct CellGather{S}
    sums::S
    counts::S
end
Adapt.@adapt_structure CellGather

# NEW SECTION: what a boundary condition reads beside the fields of its region, and keeps

"""
    other_side(name; interface=nothing)

A parameter of a boundary condition on a patch of an `Interface`, `Follows(patch) = Follows(patch, other_side(:T))`: in its law it stands for the
value of the field `name` on the other side of the face, that of the last pass of the other region. On a patch of several interfaces, `interface` names one.
"""
other_side(name::Symbol; interface=nothing) = OtherSide{name,interface}()
struct OtherSide{field,interface} <: Reference end

"""
    on_patch(name; optional=false)

A parameter of a boundary condition, `Heated(patch) = Heated(patch, on_patch(:q_rad))`: in its law it stands for the value at the face of the data `name` that a component of
the simulation owns on the patch (`PatchFieldSpec`). Where none gives it: an error, or with `optional` it is `nothing`.
"""
on_patch(name::Symbol; optional=false) = OnPatch{name,optional}()
struct OnPatch{name,optional} <: Reference end

# the values of a field at the faces of a patch
struct PatchValues{F}
    field::F
end
Adapt.@adapt_structure PatchValues
@inline there(x::PatchValues, here::Here) = @inbounds x.field[here.face.patch_index]

"""
    fields(bc, patch)

The values a boundary condition keeps on its patch, by name: `(height=face_array(patch),)`, `(X=FeatureBuffer(patch, names),)`. They are made once
and named in its functions as its parameters are; its `prepare!` fills them. Default none.
"""
fields(bc::AbstractBoundary, patch) = (;)

"""
    @maths prepare!((; names...)::MyBC) = ...

Fills the values a condition keeps (`fields(bc, patch)`) on its whole patch: at start-up, after a restart, and on every outer pass after the models'
`BeforeFlow()` update. Each name of the signature stands for the array over the faces of the patch: what it keeps, `centre`, `normal`, `area`; a parameter, a field of the region and `time` as
they are. The body is plain Julia. Default: nothing.

# Example
    @maths prepare!((; X, Ux, network)::LearnedInlet) = (pack!(X); Ux .= vec(network(X.data)))
"""
prepare!(bc::AbstractBoundary, there) = nothing
# the whole patch, where the names of `prepare!` stand for arrays
struct WholePatch{P,D,T}
    patch::P
    data::D
    time::T
end
@inline given(f::Function, ::WholePatch) = f
@inline there(x, ::WholePatch) = x
place(w::WholePatch, ::Val{S}) where S = S === :time ? w.time : S === :patch ? w.patch : S === :faces ? w.patch.faces :
    S ∈ (:centre, :normal, :area) ? getproperty(w.patch, Symbol(S, :s)) : _names_nothing(S)

# whether `bc` holds values beside fields, of its `prepare!`, a component or another region: written before each pass
prepares(bc) = which(prepare!, Tuple{typeof(bc),Any}) !== which(prepare!, Tuple{AbstractBoundary,Any}) || _holds_array(patch_data(bc))
_holds_array(x::AbstractArray) = !(x isa Union{StaticArray,AbstractRange})
_holds_array(::Union{AbstractField,CellGather,Nothing}) = false
_holds_array(xs::Union{Tuple,NamedTuple}) = any(_holds_array, values(xs))
_holds_array(::PatchValues) = true
_holds_array(x) = false

# start of a time step, for a BC with state of its own; checkpoint_state/restore_state! keep that state
begin_step!(bc::AbstractBoundary, clock) = nothing

"""
    @maths cell_source((; names...)::MyBC, ::Production) = value

An optional method, written as a law: the value of a source in the cell of the face, by the role of the source; the framework averages it
over the cell's faces with this hook and writes it into the source field before assembly.
"""
function cell_source end

"""
    @maths cell_constraint((; names...)::MyBC) = value

An optional method, written as a law: the value the cell of the face is fixed to; after relaxation the framework replaces the cell's
matrix row by it, averaged over the cell's faces with this hook.
"""
function cell_constraint end

"""
    @maths cell_value((; names...)::MyBC) = value

An optional method, written as a law: the value of the field in the cell of the face, or `nothing` for a face that sets none; the model that computes the
field averages it over the cell's faces with this hook (`cell_values!`).
"""
function cell_value end

has_cell_source(bc) = !isempty(methods(cell_source, Tuple{typeof(bc),AbstractSourceTerm,Any}))
has_cell_source(bc, term) = hasmethod(cell_source, Tuple{typeof(bc),term,Any})
has_cell_constraint(bc) = hasmethod(cell_constraint, Tuple{typeof(bc),Any})
has_cell_value(bc) = hasmethod(cell_value, Tuple{typeof(bc),Any})
has_cell_hook(bc) = has_cell_source(bc) || has_cell_constraint(bc) || has_cell_value(bc)

# NEW SECTION: the patch seen by fields and prepare!

# the faces of a patch: `patch.faces` (indices), `patch.centres`, `patch.normals`, `patch.areas`
struct PatchView{M,R}
    mesh::M
    faces::R
end
PatchView(mesh, bc::AbstractBoundary) = PatchView(mesh, patch_faces(bc))
function Base.getproperty(p::PatchView, s::Symbol)
    m, r = getfield(p, :mesh), getfield(p, :faces)
    s === :centres ? view(m.faces.centre, r) : s === :normals ? view(m.faces.normal, r) :
        s === :areas ? view(m.faces.area, r) : getfield(p, s)
end

"""
    face_array(patch, dims...)

A zeroed device array of the mesh float type with one entry per face of `patch` in its last dimension.
"""
face_array(p::PatchView, dims...) = KernelAbstractions.zeros(KernelAbstractions.get_backend(getfield(p, :mesh).boundary_cellsID),
    value_type(getfield(p, :mesh)), dims..., length(getfield(p, :faces)))

# the boundary cells with faces on a patch, in mesh order, and those faces in face order
struct PatchCells{C,R,F}
    cells::C
    ranges::R
    faces::F
end
Adapt.@adapt_structure PatchCells

function patch_cells(mesh, faces)
    cells, ranges, cf = Array(mesh.boundary_cells), Array(mesh.boundary_cell_faces_range), Array(mesh.boundary_cell_faces)
    I = eltype(cf)
    pc, pr, pf = eltype(cells)[], eltype(ranges)[], I[]
    for (j, c) ∈ enumerate(cells)
        n = length(pf)
        foreach(k -> cf[k] ∈ faces && push!(pf, cf[k]), ranges[j])
        length(pf) > n && (push!(pc, c); push!(pr, (n + 1):length(pf)))
    end
    backend = KernelAbstractions.get_backend(mesh.boundary_cellsID)
    PatchCells(adapt(backend, pc), adapt(backend, pr), adapt(backend, pf))
end

# NEW SECTION: features of a BC's patch

struct PatchFeatures{P,N}
    patch::P
    names::N
end

"""
    FeatureBuffer(patch, names)

In the `fields` of a boundary condition: the features `names` on `patch`, a column per face with the values of its
cell, resolved by name at bind (a field of the region, a row per component of a vector or tensor, or `:cell_volume`;
derived features such as `:wall_distance` are bound later, with the models); its `prepare!` calls `pack!`.
"""
FeatureBuffer(p::PatchView, names) = PatchFeatures(p, Tuple(names))
bind_storage(s, known, owner) = s
function bind_storage(s::PatchFeatures, known, owner)
    m = getfield(s.patch, :mesh)
    FeatureBuffer(n -> feature_rows(known, m, scoped_name(owner, n)), s.names, owner_cells(m, getfield(s.patch, :faces)), m)
end
feature_rows(known::NamedTuple, m, n::Symbol) = n === :cell_volume ? feature_rows(m, Val(n)) : haskey(known, n) ?
    feature_rows(n, known[n]) : throw(ArgumentError("FeatureBuffer on a patch: `$n` is not a field of the region; " *
    "its fields are $(join(keys(known), ", ")), and :cell_volume"))
feature_rows(known::NamedTuple, m, n) = throw(ArgumentError("FeatureBuffer on a patch: a feature is a name, got $n"))

# NEW SECTION: binding the data

CellGather(mesh) = (z() = KernelAbstractions.zeros(KernelAbstractions.get_backend(mesh.boundary_cellsID),
    value_type(mesh), length(mesh.cells)); CellGather(z(), z()))

# the names the functions marked @maths of `x`, a condition or an interface law, and of its parts use; `side`: only those of that side
Base.@nospecializeinfer function names_used(@nospecialize(x), @nospecialize(side=nothing), @nospecialize(functions=nothing))
    used = Symbol[]
    here = [s for s ∈ ModelFramework.signatures() if s.of_a_place && _takes(s, x, side) && (isnothing(functions) || s.f ∈ functions)]
    for s ∈ here # of several methods of a function, the one it would call
        any(r -> r.f === s.f && r.takes !== s.takes && _shadows(r.takes, s.takes, side), here) || append!(used, s.names)
    end
    foreach(p -> append!(used, names_used(p)), parts_of(x))
    unique!(used)
end
_takes(s, x, ::Nothing) = typeof(x) <: ModelFramework.component_type(s)
_takes(s, x, side) = _takes(s, x, nothing) && (!_of_a_side(s.takes) || _on_side(s.takes, typeof(side)))
_second(S) = (p = Base.unwrap_unionall(S).parameters; length(p) > 1 ? Base.rewrap_unionall(p[2], S) : Any)
_of_a_side(S) = _second(S) !== Any && typeintersect(_second(S), AbstractSide) !== Union{}
_on_side(S, side) = side <: _second(S)
# of two methods for x and its side, the one called
_shadows(R, S, ::Nothing) = R <: S
_shadows(R, S, side) = R <: S || _of_a_side(R) && _of_a_side(S) && Base.morespecific(R, S)
Base.@nospecializeinfer parts_of(@nospecialize(x)) = Fields.Untyped([getfield(x, n) for n ∈ fieldnames(typeof(x)) if n !== :patch && _is_part(getfield(x, n))])
_is_part(x) = !(x isa Union{Number,Symbol,AbstractArray,Function,Nothing,Reference,Val,Type,AbstractString,Tuple,NamedTuple}) && isstructtype(typeof(x))

# what a condition reads: fields of its region by name, and what its parameters refer to
Base.@nospecializeinfer function reads_of(@nospecialize(bc), @nospecialize(known), @nospecialize(side=nothing), @nospecialize(x=bc))
    own = fieldnames(typeof(x))
    names = filter(n -> n ∉ (:self, :here, :patch, :faces, :other, PLACE_NAMES...) && (n ∉ own || isnothing(getfield(x, n)) && haskey(known, n)), names_used(x, side))
    parts = Iterators.flatten((parts_of(x),))
    inside = [n for p ∈ parts for n ∈ fieldnames(typeof(p)) if !isnothing(getfield(p, n))] # parameters of its parts
    refs = [n => getfield(x, n) for n ∈ own if getfield(x, n) isa Reference]
    (; (n => n for n ∈ names if n ∉ inside || haskey(known, n))..., refs...)
end

# each field's BCs with what they read (by the names of the region, scoped as the model of `models` that owns the
# field), the values they keep and the cell gather; `sides` those of the interfaces on the region
# binding happens once: it is not compiled for each set of conditions
Base.@nospecializeinfer bind_data(@nospecialize(bcs::NamedTuple), @nospecialize(known::NamedTuple), @nospecialize(mesh), @nospecialize(models=nothing); @nospecialize(sides=())) =
    NamedTuple{keys(bcs)}(map(k -> _bind_data(bcs[k], known, mesh, k, field_owner(models, k), sides), keys(bcs)))
Base.@nospecializeinfer function _bind_data(@nospecialize(bcs::Tuple), @nospecialize(known), @nospecialize(mesh), name, @nospecialize(owner), @nospecialize(sides))
    gather = any(has_cell_hook, bcs) ? CellGather(mesh) : nothing
    range = isnothing(owner) ? nothing : field_range(get(fields(owner), name, nothing), value_type(mesh))
    map(bc -> _in_range(_bind_condition(bc, known, mesh, name, owner, sides, gather), range), bcs)
end
_in_range(bc, range) = bc.patch isa BoundPatch && !isnothing(range) ? (@set bc.patch.range = range) : bc
_bind_data(bcs, known, mesh, name, owner, sides) = bcs

# what a condition reads: a field of its region, the values of one across an interface, those of a component
function resolve(f, known, sides, bc, mesh, label)
    haskey(known, f) || throw(ArgumentError("$label reads `$f`, which is no parameter of it and no field of the region; its fields are " *
        join(keys(known), ", ")))
    known[f]
end
resolve(d::OtherSide, known, sides, bc, mesh, label) = PatchValues(received!(sides, d, bc, mesh, label))
resolve(d::OnPatch, known, sides, bc, mesh, label) = patch_values!(sides, d, bc, label)
function received! end
function patch_values! end

condition_reads(bc, known) = reads_of(bc, known)
Base.@nospecializeinfer function _bind_condition(@nospecialize(bc), @nospecialize(known), @nospecialize(mesh), name, @nospecialize(owner), @nospecialize(sides), @nospecialize(gather))
    p = bc.patch
    p isa BoundPatch && p.data === nothing || return bc
    storage = map(s -> bind_storage(s, known, owner), fields(bc, PatchView(mesh, bc)))
    deps = map(d -> d isa Symbol ? scoped_name(owner, d) : d, Base.structdiff(condition_reads(bc, known), storage))
    hooks = has_cell_hook(bc) ? (; gather) : (;)
    isempty(deps) && isempty(storage) && isempty(hooks) && return bc
    label = "$(nameof(typeof(bc)))(:$(_patch_name(p, get_boundaries(mesh.boundaries)))) on `$name`"
    data = merge(map(d -> resolve(d, known, sides, bc, mesh, label), deps), storage, hooks)
    @set bc.patch = BoundPatch(p.index, p.faces, data, patch_cells(mesh, p.faces), Val(law_reads(bc, data)))
end
# whether the law itself reads any of it, or its functions of the cells alone
Base.@nospecializeinfer function law_reads(@nospecialize(bc), @nospecialize(data))
    names = names_used(bc, nothing, (boundary_law,))
    :here ∈ names || any(n -> haskey(data, n), names) || !any(s -> s.f === boundary_law && _takes(s, bc, nothing), ModelFramework.signatures())
end

# a BC that reads data must have been through bind_data (a Region does it); checked when an equation,
# gradient or face view binds its BCs
Base.@nospecializeinfer function check_bound(@nospecialize(bc), @nospecialize(mesh), name)
    p = bc.patch
    p isa BoundPatch && p.data === nothing || return nothing
    reads = keys(condition_reads(bc, (;)))
    isempty(reads) && !has_cell_hook(bc) && which(fields, Tuple{typeof(bc),Any}) === which(fields, Tuple{AbstractBoundary,Any}) && return nothing
    what = isempty(reads) ? "the values of `fields(bc, patch)`" : join(("`$f`" for f ∈ reads), ", ")
    throw(ArgumentError("$(nameof(typeof(bc)))(:$(_patch_name(p, get_boundaries(mesh.boundaries)))) on `$name` " *
        "reads $what, which a Region (a Simulation) binds by field name; bind the BCs with `bind_data(bcs, fields, mesh)` outside one"))
end

# a BC whose law reads its data is applied in launches of its own; the others share one kernel, without their data
# (read by the cell hooks only), so its arguments do not grow
depends(bc) = _bound(bc, bc.patch).law isa Val{true}
shared(bcs::Tuple) = map(_law_view, filter(bc -> !depends(bc), unconnected(bcs)))
dependent(bcs::Tuple) = filter(depends, unconnected(bcs))
@inline _law_view(bc) = patch_data(bc) isa Nothing ? bc : (@set bc.patch = BoundPatch(patch_index(bc), patch_faces(bc); bc.patch.range))

patch_cell_table(bc) = _bound(bc, bc.patch).cells

# adds to each cell of `b` beside the patch of `bc` the sum of f(i) over its faces there, i their place in the patch
function add_patch_sum!(f, b, bc)
    (; cells, ranges, faces), start = patch_cell_table(bc), first(patch_faces(bc))
    isempty(cells) || foreach_cell(cells) do j
        for k ∈ ranges[j]
            b[cells[j]] += f(faces[k] - start + 1)
        end
    end
end

# NEW SECTION: prepare! and the BC state, over every BC of a region's numerics

for_boundaries(f, bcs::NamedTuple) = foreach(field -> foreach(f, field), values(bcs))
for_boundaries(f, bcs) = nothing

prepare_boundaries!(bcs, mesh, clock) = for_boundaries(bc -> _prepare!(bc, mesh, clock), bcs)
_prepare!(bc, mesh, clock) = bc.patch isa BoundPatch ? prepare!(bc, WholePatch(PatchView(mesh, bc), patch_data(bc), clock.time)) : nothing
begin_boundaries_step!(bcs, clock) = for_boundaries(bc -> begin_step!(bc, clock), bcs)

# the states of the BCs in field and BC order, `nothing` when no BC has one
function boundary_states(bcs)
    s = bcs isa NamedTuple ? Tuple(checkpoint_state(bc) for f ∈ values(bcs) for bc ∈ f) : ()
    all(isnothing, s) ? nothing : s
end
restore_boundary_states!(bcs, ::Nothing) = nothing
restore_boundary_states!(bcs, s) = foreach(restore_state!, (bc for f ∈ values(bcs) for bc ∈ f), s)

# NEW SECTION: cell hooks, averaged over the faces of each cell

struct SourceHook{T}
    term::T
end
Adapt.@adapt_structure SourceHook
struct ConstraintHook end
struct ValueHook end
@inline cell_hook(h::SourceHook, bc, here) = cell_source(bc, h.term, here)
@inline cell_hook(::ConstraintHook, bc, here) = cell_constraint(bc, here)
@inline cell_hook(::ValueHook, bc, here) = cell_value(bc, here)
# a BC has a hook only with a gather in its data, so BCs without data skip the method lookup
has_hook(h::SourceHook, bc) = _gathers(patch_data(bc)) && has_cell_source(bc, typeof(h.term))
has_hook(::ConstraintHook, bc) = _gathers(patch_data(bc)) && has_cell_constraint(bc)
has_hook(::ValueHook, bc) = _gathers(patch_data(bc)) && has_cell_value(bc)
_gathers(data::NamedTuple) = haskey(data, :gather)
_gathers(data) = false

@inline _each(f, ::Tuple{}) = nothing
@inline _each(f, t::Tuple) = (f(first(t)); _each(f, Base.tail(t)))
_each_hook(f, hook, BCs) = _each(bc -> (has_hook(hook, bc) && f(bc); nothing), BCs)
_gather(hook, ::Tuple{}) = nothing
_gather(hook, t::Tuple) = has_hook(hook, first(t)) ? patch_data(first(t)).gather : _gather(hook, Base.tail(t))

# sums of the hook over the patches in BC order, the faces of a cell in face order; then each cell with a
# contribution takes the average; returns whether any BC has the hook
function cell_average!(values, hook, BCs::Tuple, mesh, time)
    g = _gather(hook, BCs)
    g === nothing && return false
    (; sums, counts) = g
    _each_hook(bc -> _clear!(sums, counts, patch_cell_table(bc).cells), hook, BCs)
    _each_hook(bc -> _gather!(sums, counts, hook, bc, mesh, time), hook, BCs)
    _each_hook(bc -> _average!(values, sums, counts, bc, mesh), hook, BCs)
    true
end
cell_average!(values, hook, BCs, mesh, time) = false

_clear!(sums, counts, cells) = foreach_cell(cells) do j
    @inbounds sums[cells[j]], counts[cells[j]] = zero(eltype(sums)), zero(eltype(counts))
end

function _gather!(sums, counts, hook, bc, mesh, time)
    n = length(patch_cell_table(bc).cells)
    n == 0 || launch!(_gather_hook!, n, sums, counts, hook, bc, mesh.faces, time)
end

@kernel function _gather_hook!(sums, counts, hook, bc, faces, time)
    j = @index(Global)
    @inbounds begin
        table = patch_cell_table(bc)
        cID = table.cells[j]
        start = first(patch_faces(bc))
        for k ∈ table.ranges[j]
            fID = table.faces[k]
            v = cell_hook(hook, bc, Here(BoundaryFace(faces, fID, cID, fID - start + 1), patch_data(bc), time))
            if v !== nothing
                sums[cID] += v
                counts[cID] += one(eltype(counts))
            end
        end
    end
end

function _average!(values, sums, counts, bc, mesh)
    isempty(patch_faces(bc)) || launch!(_average_hook!, length(patch_faces(bc)), values, sums, counts,
        mesh.boundary_cellsID, first(patch_faces(bc)))
end

# the write is the same from every face of a cell; a cell without a contribution keeps its value
@kernel function _average_hook!(values, sums, counts, boundary_cellsID, start)
    i = @index(Global)
    @inbounds begin
        cID = boundary_cellsID[i + start - 1]
        count = counts[cID]
        count > zero(count) && (values[cID] = sums[cID]/count)
    end
end

# a BC with a cell source needs that source in the equation of its field, checked when the equation binds
function check_cell_sources(bcs::Tuple, sources, mesh, name)
    for bc ∈ bcs
        has_cell_source(bc) && !any(s -> has_cell_source(bc, typeof(s)), sources) || continue
        role = nameof(Base.unwrap_unionall(first(methods(cell_source, Tuple{typeof(bc),Any,Any})).sig.parameters[3]))
        throw(ArgumentError("$(nameof(typeof(bc)))(:$(_patch_name(bc.patch, get_boundaries(mesh.boundaries)))) sets the $role source " *
            "of `$name` in its cells, but the equation of `$name` has none. Fix: write `== $role(S)` in place of `== Source(S)`"))
    end
end
check_cell_sources(bcs, sources, mesh, name) = nothing

# the source fields of `sources` that BCs set in their cells, before assembly
cell_sources!(sources::Tuple, BCs, mesh, time) = _each(s -> _cell_source!(s, BCs, mesh, time), sources)
_cell_source!(s::Source, BCs, mesh, time) = nothing
_cell_source!(s::AbstractSourceTerm, BCs, mesh, time) = (cell_average!(s.field.values, SourceHook(s), BCs, mesh, time); nothing)
_cell_source!(s, BCs, mesh, time) = nothing

# rows of the cells BCs constrain: zero off-diagonals, unit diagonal, the averaged value on the right
function cell_constraints!(eqn, BCs::Tuple, mesh, time)
    _gather(ConstraintHook(), BCs) === nothing && return nothing
    A, b = _A(eqn), _b(eqn, nothing)
    _each_hook(ConstraintHook(), BCs) do bc
        isempty(patch_faces(bc)) || launch!(_fix_row!, length(patch_faces(bc)),
            _rowptr(A), _nzval(A), eqn.equation.diag_nz, b, mesh.boundary_cellsID, first(patch_faces(bc)))
    end
    cell_average!(b, ConstraintHook(), BCs, mesh, time)
    nothing
end
cell_constraints!(eqn, BCs, mesh, time) = nothing

# every face of a cell writes the same row
@kernel function _fix_row!(rowptr, nzval, diag_nz, b, boundary_cellsID, start)
    i = @index(Global)
    @inbounds begin
        cID = boundary_cellsID[i + start - 1]
        z = zero(eltype(nzval))
        for nzi ∈ rowptr[cID]:(rowptr[cID+1] - 1)
            nzval[nzi] = z
        end
        nzval[diag_nz[cID]] = one(eltype(nzval))
        b[cID] = zero(eltype(b))
    end
end

export check_bc, dependencies, other_side, on_patch, prepare!, face_array, patch_data, bind_data, cell_source, cell_constraint, cell_value, law_reads_data

# NEW SECTION: the contract of a boundary condition

"""
    check_bc(bc)

Checks the required part of the boundary-condition contract, as bind does: a field `patch` (the patch name,
swapped at bind for the patch) and a method `boundary_law(bc, face, data, step)`, unless `connects(bc)`. Optional, with documented
defaults: a field `value` (in the element type of its field after `specialise`), `dependencies`, `fields(bc, patch)`,
`prepare!`, `begin_step!`, `checkpoint_state`, `restore_state!`, `cell_source`, `cell_constraint`, `cell_value`,
`kernel_view`, `face_value` and `normal_gradient` overrides, and the traits `impermeable`, `iswall`,
`carries_shear`, `connects`, `fixes_value`, `leaves_value`, `upwind_biased`, `foam_patch_type`. Template: `docs/templates/bc_template.jl`.
"""
function check_bc(bc::AbstractBoundary)
    B = typeof(bc)
    hasfield(B, :patch) || throw(ArgumentError("$(nameof(B)) has no field `patch`: a boundary condition is " *
        "`struct $(nameof(B)){P,V} <: AbstractBoundary; patch::P; value::V; end` (docs/templates/bc_template.jl)"))
    # a law may dispatch on the value type, which specialise sets after bind
    connects(bc) || !isempty(methods(boundary_law, Tuple{Base.typename(B).wrapper,Any,Any,Any})) || throw(MissingMethodError(:boundary_law, B,
        "Define `boundary_law(bc::$(nameof(B)), face, data, step)` returning a response (`Value`, `Gradient`, " *
        "`Mixed`, `DiffusiveFlux`, `Tangential` or `LaggedValue`); see docs/templates/bc_template.jl."))
    nothing
end

contract(::Type{<:AbstractBoundary}) = (required=(boundary_law,), optional=(dependencies, fields, prepare!, begin_step!,
    checkpoint_state, restore_state!, cell_source, cell_constraint, cell_value, kernel_view, specialise, face_value,
    normal_gradient, law_reads_data, impermeable, iswall, carries_shear, connects, fixes_value, leaves_value, upwind_biased, foam_patch_type))

# per-cell sums and counts shared by the cell hooks of one field's BCs
struct CellGather{S}
    sums::S
    counts::S
end
Adapt.@adapt_structure CellGather

# NEW SECTION: dependencies and hooks of a boundary condition

"""
    dependencies(bc)

The fields the law and hooks of `bc` read, as `(name = :field, ...)` or `(:field, ...)`. Bind resolves them
by field name into the `data` that `boundary_law`, `prepare!` and the cell hooks receive. Define it on the
type (or the instance); default none. A BC whose law reads its data is applied in launches of its own; one whose data
only its cell hooks read defines `law_reads_data(::Type{<:MyBC}) = false` and stays in the shared kernel.
"""
dependencies(::Type{<:AbstractBoundary}) = ()

"""
    other_side(name; interface=nothing)

In the `dependencies` of a boundary condition on a patch of an `Interface`, `(T_other = other_side(:T),)`: the values of
the field `name` on the other side, at the faces of the patch, `data.T_other[face.patch_index]`. They are those of the
last pass of the other region. On a patch of several interfaces, `interface` names one.
"""
other_side(name::Symbol; interface=nothing) = OtherSide(name, interface)
struct OtherSide
    field::Symbol
    interface::Union{Nothing,Symbol}
end

"""
    on_patch(name; optional=false)

In the `dependencies` of a boundary condition, `(q = on_patch(:q_rad),)`: the face data `name` that a component of the
simulation owns on the patch (`PatchFieldSpec`), at a face `data.q[face.patch_index]`. Where none gives it: an error, or with `optional` `data.q === nothing`.
"""
on_patch(name::Symbol; optional=false) = OnPatch(name, optional)
struct OnPatch
    name::Symbol
    optional::Bool
end

"""
    fields(bc, patch)

The values a boundary condition keeps on its patch, by name: `(height=face_array(patch),)`, `(X=FeatureBuffer(patch, names),)`. They are made once
and are part of the `data` of its law; its `prepare!` fills them. Default none.
"""
fields(bc::AbstractBoundary, patch) = (;)

"""
    prepare!(bc, patch, data, clock)

Fills the values `bc` keeps (`fields(bc, patch)`) on its whole patch, outside kernels: at start-up, after a restart,
and on every outer pass after the models' `BeforeFlow()` update. Default: nothing.
"""
prepare!(bc::AbstractBoundary, patch, data, clock) = nothing

# whether `bc` holds values beside fields, of its `prepare!`, a component or another region: written before each pass
prepares(bc) = which(prepare!, Tuple{typeof(bc),Any,Any,Any}) !== which(prepare!, Tuple{AbstractBoundary,Any,Any,Any}) || _holds_array(patch_data(bc))
_holds_array(x::AbstractArray) = !(x isa Union{StaticArray,AbstractRange})
_holds_array(::Union{AbstractField,CellGather,Nothing}) = false
_holds_array(xs::Union{Tuple,NamedTuple}) = any(_holds_array, values(xs))
_holds_array(x) = false

# start of a time step, for a BC with state of its own; checkpoint_state/restore_state! keep that state
begin_step!(bc::AbstractBoundary, clock) = nothing

"""
    cell_source(bc, term, face, data)

An optional method: the value of the source `term` in the cell of `face`, dispatched on the role of the source (`::Production`); the framework averages it
over the cell's faces with this hook and writes it into the source field before assembly.
"""
function cell_source end

"""
    cell_constraint(bc, face, data)

An optional method: the value the cell of `face` is fixed to; after relaxation the framework replaces the cell's
matrix row by it, averaged over the cell's faces with this hook.
"""
function cell_constraint end

"""
    cell_value(bc, face, data)

An optional method: the value of the field in the cell of `face`, or `nothing` for a face that sets none; the model that computes the
field averages it over the cell's faces with this hook (`cell_values!`).
"""
function cell_value end

has_cell_source(bc) = !isempty(methods(cell_source, Tuple{typeof(bc),AbstractSourceTerm,Any,Any}))
has_cell_source(bc, term) = hasmethod(cell_source, Tuple{typeof(bc),term,Any,Any})
has_cell_constraint(bc) = hasmethod(cell_constraint, Tuple{typeof(bc),Any,Any})
has_cell_value(bc) = hasmethod(cell_value, Tuple{typeof(bc),Any,Any})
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

# each field's BCs with their data: dependencies resolved by field name (scoped as the model of `models` that owns the
# field), the values it keeps and the cell gather; `sides` those of the interfaces on the region
bind_data(bcs::NamedTuple, known::NamedTuple, mesh, models=nothing; sides=()) =
    NamedTuple{keys(bcs)}(map(k -> _bind_data(bcs[k], known, mesh, k, field_owner(models, k), sides), keys(bcs)))
function _bind_data(bcs::Tuple, known, mesh, name, owner, sides)
    gather = any(has_cell_hook, bcs) ? CellGather(mesh) : nothing
    map(bc -> _bind_data(bc, known, mesh, name, owner, sides, gather), bcs)
end
_bind_data(bcs, known, mesh, name, owner, sides) = bcs

# a dependency of a BC: a field of its region, or the values of one across an interface
function resolve(f, known, sides, bc, mesh, label)
    haskey(known, f) || throw(ArgumentError("$label reads `$f`, not a field of the region; its fields are " *
        join(keys(known), ", ")))
    known[f]
end
resolve(d::OtherSide, known, sides, bc, mesh, label) = received!(sides, d, bc, mesh, label)
resolve(d::OnPatch, known, sides, bc, mesh, label) = patch_values!(sides, d, bc, label)
function received! end
function patch_values! end

function _bind_data(bc, known, mesh, name, owner, sides, gather)
    p = bc.patch
    p isa BoundPatch && p.data === nothing || return bc
    deps = map(d -> scoped_name(owner, d), reads(bc))
    storage = map(s -> bind_storage(s, known, owner), fields(bc, PatchView(mesh, bc)))
    hooks = has_cell_hook(bc) ? (; gather) : (;)
    isempty(deps) && isempty(storage) && isempty(hooks) && return bc
    label = "$(nameof(typeof(bc)))(:$(_patch_name(p, get_boundaries(mesh.boundaries)))) on `$name`"
    clash = intersect(keys(deps), keys(storage))
    isempty(clash) || throw(ArgumentError("$label: `fields` has $(join(clash, ", ")), also names of its dependencies"))
    data = merge(map(d -> resolve(d, known, sides, bc, mesh, label), deps), storage, hooks)
    @set bc.patch = BoundPatch(p.index, p.faces, data, patch_cells(mesh, p.faces))
end

# a BC that reads data must have been through bind_data (a Region does it); checked when an equation,
# gradient or face view binds its BCs
function check_bound(bc, mesh, name)
    p = bc.patch
    p isa BoundPatch && p.data === nothing && _needs_data(bc) || return nothing
    what = isempty(dependencies(bc)) ? "the values of `fields(bc, patch)`" : join(("`$f`" for f ∈ values(reads(bc))), ", ")
    throw(ArgumentError("$(nameof(typeof(bc)))(:$(_patch_name(p, get_boundaries(mesh.boundaries)))) on `$name` " *
        "reads $what, which a Region (a Simulation) binds by field name; bind the BCs with `bind_data(bcs, fields, mesh)` outside one"))
end
_needs_data(bc) = !isempty(dependencies(bc)) || has_cell_hook(bc) ||
    which(fields, Tuple{typeof(bc),Any}) !== which(fields, Tuple{AbstractBoundary,Any})

# a BC whose law reads its data is applied in launches of its own; the others share one kernel, without their data
# (read by the cell hooks only), so its arguments do not grow
law_reads_data(::Type{<:AbstractBoundary}) = true
law_reads_data(bc) = law_reads_data(typeof(bc))
depends(bc) = !(patch_data(bc) isa Nothing) && law_reads_data(bc)
shared(bcs::Tuple) = map(_law_view, filter(bc -> !depends(bc), unconnected(bcs)))
dependent(bcs::Tuple) = filter(depends, unconnected(bcs))
@inline _law_view(bc) = patch_data(bc) isa Nothing ? _unbound(bc) : (@set bc.patch = BoundPatch(patch_index(bc), patch_faces(bc)))
# the type-level part of check_bound, at every launch: free for a BC without dependencies
@inline _unbound(bc) = isempty(dependencies(bc)) ? bc : throw(ArgumentError(
    "$(nameof(typeof(bc))) on patch $(patch_index(bc)) reads fields it was not bound to; see `bind_data`"))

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
_prepare!(bc, mesh, clock) = bc.patch isa BoundPatch ? prepare!(bc, PatchView(mesh, bc), patch_data(bc), clock) : nothing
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
@inline cell_hook(h::SourceHook, bc, face, data) = cell_source(bc, h.term, face, data)
@inline cell_hook(::ConstraintHook, bc, face, data) = cell_constraint(bc, face, data)
@inline cell_hook(::ValueHook, bc, face, data) = cell_value(bc, face, data)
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
function cell_average!(values, hook, BCs::Tuple, mesh)
    g = _gather(hook, BCs)
    g === nothing && return false
    (; sums, counts) = g
    _each_hook(bc -> _clear!(sums, counts, patch_cell_table(bc).cells), hook, BCs)
    _each_hook(bc -> _gather!(sums, counts, hook, bc, mesh), hook, BCs)
    _each_hook(bc -> _average!(values, sums, counts, bc, mesh), hook, BCs)
    true
end
cell_average!(values, hook, BCs, mesh) = false

_clear!(sums, counts, cells) = foreach_cell(cells) do j
    @inbounds sums[cells[j]], counts[cells[j]] = zero(eltype(sums)), zero(eltype(counts))
end

function _gather!(sums, counts, hook, bc, mesh)
    n = length(patch_cell_table(bc).cells)
    n == 0 || launch!(_gather_hook!, n, sums, counts, hook, bc, mesh.faces)
end

@kernel function _gather_hook!(sums, counts, hook, bc, faces)
    j = @index(Global)
    @inbounds begin
        table = patch_cell_table(bc)
        cID = table.cells[j]
        start = first(patch_faces(bc))
        for k ∈ table.ranges[j]
            fID = table.faces[k]
            v = cell_hook(hook, bc, BoundaryFace(faces, fID, cID, fID - start + 1), patch_data(bc))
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
        role = nameof(Base.unwrap_unionall(first(methods(cell_source, Tuple{typeof(bc),Any,Any,Any})).sig.parameters[3]))
        throw(ArgumentError("$(nameof(typeof(bc)))(:$(_patch_name(bc.patch, get_boundaries(mesh.boundaries)))) sets the $role source " *
            "of `$name` in its cells, but the equation of `$name` has none. Fix: write `== $role(S)` in place of `== Source(S)`"))
    end
end
check_cell_sources(bcs, sources, mesh, name) = nothing

# the source fields of `sources` that BCs set in their cells, before assembly
cell_sources!(sources::Tuple, BCs, mesh) = _each(s -> _cell_source!(s, BCs, mesh), sources)
_cell_source!(s::Source, BCs, mesh) = nothing
_cell_source!(s::AbstractSourceTerm, BCs, mesh) = (cell_average!(s.field.values, SourceHook(s), BCs, mesh); nothing)
_cell_source!(s, BCs, mesh) = nothing

# rows of the cells BCs constrain: zero off-diagonals, unit diagonal, the averaged value on the right
function cell_constraints!(eqn, BCs::Tuple, mesh)
    _gather(ConstraintHook(), BCs) === nothing && return nothing
    A, b = _A(eqn), _b(eqn, nothing)
    _each_hook(ConstraintHook(), BCs) do bc
        isempty(patch_faces(bc)) || launch!(_fix_row!, length(patch_faces(bc)),
            _rowptr(A), _nzval(A), eqn.equation.diag_nz, b, mesh.boundary_cellsID, first(patch_faces(bc)))
    end
    cell_average!(b, ConstraintHook(), BCs, mesh)
    nothing
end
cell_constraints!(eqn, BCs, mesh) = nothing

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
        b[cID] = z
    end
end

export Region, field_units, NotAMeshError, AbstractBoundEquation, on_geometry!, cell_view!

# supertype of the bound equations a region logs
abstract type AbstractBoundEquation end

"""
    Region{D,C}

One region of a simulation: `name`, its `domain` (today a mesh) and the simulation's `clock`,
the fields by name, the numerics (schemes, solver settings, boundary conditions) and the models
(today's `Physics`, until models are bound parts). Code reaches
the mesh through `mesh(region)` and the domain through `domain(region)`. Objects bound with
`region=` take its mesh and clock; equations bound so are logged by the run.
"""
struct Region{D<:AbstractDomain,C<:Clock,F<:NamedTuple,N,M}
    name::Symbol
    domain::D
    clock::C
    fields::F
    numerics::N
    models::M
    views::Vector{Pair} # cell views of face coefficients, read when terms are bound
    refresh::Vector{Function} # run after update_geometry!, registered by on_geometry!
    equations::Vector{AbstractBoundEquation} # bound with region=, in order: the run log's equations
    predicted::Vector{Union{AbstractField,Pair}} # fields and `lag => field` pairs registered by predict!
    old_levels::Vector{Pair} # field => its old level, made by old()
    initial::Vector{Function} # set predicted fields from the initial state, registered by predict!
    step_start::Vector{Function} # registered by on_step_start!
    output::Vector{Pair{Symbol,Any}} # name => field written with the results, in order, registered by output!
    restart::Vector{Pair{Symbol,Any}} # name => field carried between steps beyond the cell fields, by restart_data!
    bound::IdDict{Tuple,AbstractField} # gradients and face views bound on the region, shared by its algorithm and models
    declarations::Dict{Symbol,Union{FieldSpec,ScalarSpec,PatchFieldSpec}} # name => the FieldSpec of each field a model declares
    lagged::Vector{NamedTuple{(:field, :lag, :old)}} # (field, lag, old) of the solved model fields whose coefficients take the predicted value
    shared::Vector{Pair{Symbol,Any}} # name => field an algorithm offers its models, by share!
end
Region(name, domain, clock, fields, numerics, models=nothing) = Region(name, domain, clock, fields,
    _specialised(numerics, fields, domain), models, Pair[], Function[], AbstractBoundEquation[], Union{AbstractField,Pair}[], Pair[], Function[], Function[],
    Pair{Symbol,Any}[], Pair{Symbol,Any}[], IdDict{Tuple,AbstractField}(), Dict{Symbol,Union{FieldSpec,ScalarSpec,PatchFieldSpec}}(),
    NamedTuple{(:field, :lag, :old)}[], Pair{Symbol,Any}[])
nonvalue(@nospecialize(T::Type{<:Region})) = true

"""
    field_units(region, φ)

The SI dimensions the field `φ` of `region` is declared with (`FieldSpec(...; units)`), or `nothing`.
"""
function field_units(r::Region, φ)
    n = something(findfirst(f -> f === φ, r.fields), _name_of(r.shared, φ), Some(nothing))
    s = isnothing(n) ? nothing : get(r.declarations, n, nothing)
    s isa FieldSpec ? s.units : nothing
end
# each field's boundary conditions in its element type with their data, the fields found by name
_specialised(numerics, fields, mesh) = hasproperty(numerics, :boundaries) && numerics.boundaries isa NamedTuple ?
    (@set numerics.boundaries = specialise(_bound_data(numerics.boundaries, fields, mesh), fields, mesh)) : numerics
# a region without fields (today's force and wall-shear queries) binds no boundary data
_bound_data(bcs, fields, mesh) = isempty(fields) ? bcs : bind_data(bcs, fields, mesh)

region_boundaries(r::Region) = hasproperty(r.numerics, :boundaries) ? r.numerics.boundaries : nothing
prepare_boundaries!(r::Region) = prepare_boundaries!(region_boundaries(r), r.domain, r.clock)

"""
    NotAMeshError(domain)

Raised by `mesh(region)` when the region's domain is not a mesh.
"""
struct NotAMeshError <: Exception
    domain::Type
end
Base.showerror(io::IO, e::NotAMeshError) = print(io, "NotAMeshError: the domain of this region is a ",
    nameof(e.domain), ", not a mesh; use `domain(region)` for code that works on any domain")

"""
    domain(region)

The domain of `region`.
"""
domain(r::Region) = r.domain

"""
    mesh(region)

The mesh of `region`; a `NotAMeshError` when its domain is not a mesh.
"""
mesh(r::Region{<:AbstractMesh}) = r.domain
mesh(r::Region) = throw(NotAMeshError(typeof(r.domain)))

"""
    cell_view!(region, face, cell)

Declares `cell` as the cell view of the face coefficient `face` on `region`: a `ViscousStress(face, U)`
bound in this region reads it on interior faces. Until stage 7a the algorithm declares it; then
the flow model does.
"""
cell_view!(r::Region, face, cell) = (push!(r.views, face => cell); r)

"""
    on_geometry!(region, f)

Runs `f()` and registers it with `region`, to run again after `update_geometry!` recomputes its mesh
geometry: `f` computes data derived from the geometry and kept between steps (wall distance, gravity
height, zone masks). With `region = nothing` (an object made outside a simulation) it only runs `f()`.
"""
on_geometry!(r::Region, f) = (f(); push!(r.refresh, f); nothing)
on_geometry!(::Nothing, f) = (f(); nothing)

"""
    predict!(region, fields...; initial=nothing)

Declares fields read explicitly in a step (a face flux, an effective viscosity, a gradient result)
that the driver predicts at the start of each step when the region's time scheme has a predictor
(`CrankNicolson`, `BDF2`): it keeps their old level and extrapolates them linearly to the new time level,
the first step excepted. `lag => field` puts the prediction of `field` into `lag` and leaves
`field` as it is. `initial()` sets the fields from the initial state before the first step.
"""
function predict!(r::Region, fields...; initial=nothing)
    append!(r.predicted, fields)
    isnothing(initial) || push!(r.initial, initial)
    nothing
end

"""
    old(region, φ, k=1)

The old level `k` of `φ` in `region`: its value at the start of the current time step (`k = 1`,
before any prediction) or `k - 1` steps before. Made on the first request; the driver keeps it in a
transient run, and the first step of a run sets every level. A constant has no level and is
returned as it is.
"""
old(r::Region, φ, k::Integer) = k == 1 ? old(r, φ) : old(r, old(r, φ, k - 1)) # level k is level 1 of level k - 1
function old(r::Region, φ)
    i = findfirst(p -> p.first === φ, r.old_levels)
    isnothing(i) || return r.old_levels[i].second
    o = _old_like(φ, mesh(r))
    o === φ || push!(r.old_levels, φ => o)
    o
end
# uninitialised: the first shift writes it before anything reads it
_old_like(f::ScalarField, m) = ScalarField(similar(f.values), m)
_old_like(f::FaceScalarField, m) = FaceScalarField(similar(f.values), m)
_old_like(f::VectorField, m) = VectorField(_old_like(f.x, ()), _old_like(f.y, ()), _old_like(f.z, ()), m)
_old_like(f::FaceVectorField, m) = FaceVectorField(_old_like(f.x, ()), _old_like(f.y, ()), _old_like(f.z, ()), m)
_old_like(f::TensorField, m) = TensorField(map(c -> _old_like(getfield(f, c), ()),
    (:xx, :xy, :xz, :yx, :yy, :yz, :zx, :zy, :zz))..., m)
_old_like(f::ConstantScalar, m) = f

"""
    on_step_start!(region, f)

Registers `f()` with `region`, to run at the start of each time step after the clock advances and
before the driver shifts and predicts the old levels: work that needs the finished step.
"""
on_step_start!(r::Region, f) = (push!(r.step_start, f); nothing)

"""
    output!(region, name, field)

Marks `field` for output: the writer writes it with the results under `name`, after the fields marked
before it. Until models declare their fields (stage 7a) the adapter marks what today's cases write;
an algorithm adds its work fields at write time (`output_fields`).
"""
output!(r::Region, name::Symbol, field) = (push!(r.output, name => field); nothing)

"""
    restart_data!(region, name, field)

Marks `field` (or a tuple of arrays) as state `region` carries from one step to the next, under `name`:
`snapshot` copies it and `restore!` puts it back. The cell and face fields of the region are restart
data already; a component marks what else it cannot rebuild (a face flux, the running mean of a monitor).
Until models declare their fields (stage 7a) the algorithm that allocates such a field marks it.
"""
function restart_data!(r::Region, name::Symbol, field)
    i = findfirst(p -> p.first === name, r.restart)
    taken = !isnothing(i) && r.restart[i].second !== field || haskey(r.fields, name) && r.fields[name] !== field
    taken && throw(ArgumentError("restart data $name: the region has another field of that name; give this one another name"))
    isnothing(i) && push!(r.restart, name => field)
    nothing
end
restart_data!(::Nothing, name, field) = nothing

# the field marked `name` with restart_data! (the face flux `phi`, a gradient `gradU`), or nothing
function restart_field(r::Region, name::Symbol)
    i = findfirst(p -> p.first === name, r.restart)
    isnothing(i) ? nothing : r.restart[i].second
end

"""
    share!(region, name, field)

Offers `field`, made by the algorithm (the effective viscosity `mueff`), to the models of `region` under
`name`: a model lists `name` in its `dependencies`. Interim until the flow model owns these fields.
"""
share!(r::Region, name::Symbol, field) = (push!(r.shared, name => field); field)
_name_of(pairs, φ) = (i = findfirst(p -> p.second === φ, pairs); isnothing(i) ? nothing : pairs[i].first)
shared_field(r::Region, name::Symbol) = (i = findfirst(p -> p.first === name, r.shared); isnothing(i) ? nothing : r.shared[i].second)

# NEW SECTION. Fields carried from step to step

_carried(::Union{ScalarField,VectorField,TensorField,FaceScalarField,FaceVectorField}) = true
_carried(_) = false

"""
    state_fields(region)

`name => field` pairs of every field `region` carries from one step to the next: its cell and face fields, the
restart data marked with `restart_data!`, then each field the driver keeps old levels of and those
levels (`<name>_0`, `<name>_0_0`). A field without a name takes `level<i>`, its place in the list.
"""
function state_fields(r::Region)
    list = Pair{Symbol,Any}[n => f for (n, f) ∈ pairs(r.fields) if _carried(f)]
    known(f) = findfirst(p -> p.second === f, list)
    add!(name, f) = (isnothing(known(f)) && push!(list, name => f); list[known(f)].first)
    # a cell or face field marked as restart data takes that name: the face flux is `phi`, as in OpenFOAM's files
    foreach(((n, f),) -> (i = known(f); isnothing(i) ? push!(list, n => f) : (list[i] = n => f)), r.restart)
    for (f, o) ∈ r.old_levels
        name = add!(Symbol(:level, length(list) + 1), f)
        add!(Symbol(name, :_0), o)
    end
    list
end

# predict!, old, on_step_start!, output! and restart_data! stay unexported: interim until models declare their fields (8b); predict! would clash
# with StatsAPI

# the mesh and clock of an object bound with `region=`; outside a region, a clock at time zero
region_mesh(r::Region) = mesh(r)
region_mesh(::Nothing) = throw(ArgumentError("give `region=` or `mesh=`"))
region_clock(r::Region, mesh) = r.clock
region_clock(::Nothing, mesh) = Clock(value_type(mesh))
# the cell view of the face coefficient `face` declared on `region`, if any
function declared_view(r::Region, face)
    i = findlast(p -> p.first === face, r.views)
    i === nothing ? nothing : r.views[i].second
end
declared_view(::Nothing, face) = nothing
# an equation bound with `region=` is logged by the run of that region
register!(r::Region, e::AbstractBoundEquation) = (push!(r.equations, e); nothing)
register!(::Nothing, e) = nothing

export Region, field_units, NotAMeshError, AbstractBoundEquation, on_geometry!, cell_view!, old

# supertype of the bound equations a region logs
abstract type AbstractBoundEquation end

# mutable: passed by reference, like Bound (inline copies slow native compilation)
"""
    Region{D,C}

One region of a simulation: `name`, its `domain` (today a mesh) and the simulation's `clock`,
the fields by name, the numerics (schemes, solver settings, boundary conditions) and the models
(today's `Physics`, until models are bound parts). Code reaches
the mesh through `mesh(region)` and the domain through `domain(region)`. Objects bound with
`region=` take its mesh and clock; equations bound so are logged by the run.
"""
mutable struct Region{D<:AbstractDomain,C<:Clock,F<:NamedTuple,N,M}
    const name::Symbol
    const domain::D
    const clock::C
    const fields::F
    const numerics::N
    const models::M
    const views::Vector{Pair} # cell views of face coefficients, read when terms are bound
    const refresh::Vector{Function} # run after update_geometry!, registered by on_geometry!
    const equations::Vector{AbstractBoundEquation} # bound with region=, in order: the run log's equations
    const predicted::Vector{Pair} # field => the range its predicted values are checked against (`nothing`: the sign test)
    const old_levels::Vector{Pair} # field => its old level, made by old()
    const solved::Vector{Pair} # field => its value at the last solve of a midpoint scheme, made by last_solved()
    const densities::Vector{Pair} # field => the coefficient ρ of its Time term: a midpoint step advances ρφ
    const given::Set{Symbol} # fields with an initial value from the case: their derived! is skipped at start-up
    const rates::Vector{NamedTuple} # under a scheme that keeps a rate: (phi, rho, rate, source) of a Time term, (; result, part) of a rate()
    const output::Vector{Pair{Symbol,Any}} # name => field written with the results, in order, registered by output!
    const restart::Vector{Pair{Symbol,Any}} # name => field carried between steps beyond the cell fields, by restart_data!
    const fluxes::Vector{AbstractField} # the restart data that are face fluxes, signed by the face orientation
    const bound::IdDict{Tuple,AbstractField} # gradients and face views bound on the region, shared by its algorithm and models
    const declarations::Dict{Symbol,Union{FieldSpec,ScalarSpec,PatchFieldSpec}} # name => the FieldSpec of each field a model declares
    const shared::Vector{Pair{Symbol,Any}} # name => field an algorithm offers its models, by share!
    const names::Vector{Pair{Symbol,Any}} # name => field of the algorithm's and models' parts, for the checkpoint
    const sourced::Set{Symbol} # fields whose user sources an equation took at bind
    const pool::IdDict{Any,Any} # key => work array whose values live inside one framework call (pooled)
end
# `sides`: those of the interfaces the region is on
Region(name, domain, clock, fields, numerics, models=nothing; sides=()) = Region(name, domain, clock, fields,
    _specialised(numerics, fields, domain, models, sides), models, Pair[], Function[], AbstractBoundEquation[], Pair[], Pair[], Pair[], Pair[], Set{Symbol}(), NamedTuple[],
    Pair{Symbol,Any}[], Pair{Symbol,Any}[], AbstractField[], IdDict{Tuple,AbstractField}(), Dict{Symbol,Union{FieldSpec,ScalarSpec,PatchFieldSpec}}(),
    Pair{Symbol,Any}[], Pair{Symbol,Any}[], Set{Symbol}(), IdDict{Any,Any}())
nonvalue(@nospecialize(T::Type{<:Region})) = true

"""
    field_units(region, name)
    field_units(region, φ)

The SI dimensions the field `name` (or the field `φ`) of `region` is declared with (`FieldSpec(...; units)`), or
`nothing`.
"""
field_units(r::Region, n::Symbol) = (s = get(r.declarations, n, nothing); s isa FieldSpec ? s.units : nothing)
# a constant is a value, so only a field with storage is found by identity
field_units(r::Region, φ::AbstractField) =
    (n = isbits(φ) ? nothing : findfirst(f -> f === φ, r.fields); isnothing(n) ? nothing : field_units(r, n))
# each field's boundary conditions in its element type with their data, the fields found by name
_specialised(numerics, fields, mesh, models, sides) = hasproperty(numerics, :boundaries) && numerics.boundaries isa NamedTuple ?
    (@set numerics.boundaries = specialise(_bound_data(numerics.boundaries, fields, mesh, models, sides), fields, mesh)) : numerics
# a region without fields (today's force and wall-shear queries) binds no boundary data
_bound_data(bcs, fields, mesh, models, sides) = isempty(fields) ? bcs : bind_data(bcs, fields, mesh, models; sides)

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

The mesh of `region` (a mesh is its own); a `NotAMeshError` when its domain is not a mesh.
"""
mesh(r::Region{<:AbstractMesh}) = r.domain
mesh(r::Region) = throw(NotAMeshError(typeof(r.domain)))
mesh(m::AbstractMesh) = m

exchange!(r::Region, x) = exchange!(mesh(r), x)
owned(r::Region, φ) = owned(mesh(r), φ)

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

# the region's work array for `key`, made by `make()` once: its values live inside one framework call (the face values
# of a gradient or a flux, a limiter's work), so the calls that share it never nest; a new one outside a region
pooled(make, r::Region, key) = get!(make, r.pool, key)
pooled(make, ::Nothing, key) = make()

# a field the driver predicts at the start of each step under a scheme with a predictor, its predicted values checked
# against `range` (`nothing`: they keep the sign of the old level; a vector or a flux is not checked)
predicted!(r::Region, field, range=nothing) = (any(p -> p.first === field, r.predicted) || push!(r.predicted, field => range); nothing)

# the region whose components are being bound: `old(φ)` in a setup takes its levels from it
const BINDING = ScopedValues.ScopedValue{Any}(nothing)

"""
    old(φ, k=1)
    old(region, φ, k=1)

The old level `k` of `φ`: its value at the start of the current time step (`k = 1`, before any
prediction) or `k - 1` steps before. Made on the first request; the driver keeps it in a transient
run, and the first step of a run sets every level. A constant has no level and is returned as it
is. `old(φ)` is written in a model's or algorithm's `setup`, which binds it to the region being set up.
"""
old(r::Region, φ, k::Integer) = k == 1 ? old(r, φ) : old(r, old(r, φ, k - 1)) # level k is level 1 of level k - 1
old(φ::AbstractField, k::Integer=1) = (r = BINDING[]; r isa Region || throw(ArgumentError(
    "old(φ) is written in a setup, which binds it to the region of the simulation; elsewhere give the region, old(region, φ)")); old(r, φ, k))
function old(r::Region, φ)
    i = findfirst(p -> p.first === φ, r.old_levels)
    isnothing(i) || return r.old_levels[i].second
    o = φ isa ConstantScalar ? φ : zero(φ)
    o === φ || push!(r.old_levels, φ => o)
    o
end

# the value of φ where a midpoint scheme last solved it, before the advance to tⁿ⁺¹: kept by the driver from step to step
function last_solved(r::Region, φ)
    i = findfirst(p -> p.first === φ, r.solved)
    isnothing(i) || return r.solved[i].second
    push!(r.solved, φ => zero(φ))
    last(r.solved).second
end

# the coefficient ρ of the Time term of φ, a cell field: ρφ is what a midpoint step advances (`nothing` for unit density)
conserved!(r::Region, φ, ρ::ScalarField) = (any(q -> q.first === φ, r.densities) || push!(r.densities, φ => ρ); nothing)
conserved!(r::Region, φ, ρ) = nothing
conserved_density(r::Region, φ) = (i = findfirst(q -> q.first === φ, r.densities); isnothing(i) ? nothing : r.densities[i].second)

# the rate a Time term keeps under its scheme (restart data `name`), and the source array its assembly reads, which
# the driver fills at the start of each step from the old levels of `phi` and `rho` and the rate
function keep_rate!(r::Region, name::Symbol, phi, rho, rate, source; oriented=false)
    restart_data!(r, name, rate; oriented)
    old(r, phi); old(r, rho)
    push!(r.rates, (; phi, rho, rate, source))
    nothing
end
# the result of a rate of an explicit quantity and `part`, the rate before it that enters its evaluation: the old level the
# driver advances the result with, or the driver's sum over the stages of a multi-stage step
keep_rate!(r::Region, result, part=old(r, result)) = (old(r, result); push!(r.rates, (; result, part)); part)

"""
    output!(region, name, field)

Marks `field` for output: the writer writes it with the results under `name`, after the fields marked
before it. Until models declare their fields (stage 7a) the adapter marks what today's cases write;
an algorithm adds its work fields at write time (`output_fields`).
"""
output!(r::Region, name::Symbol, field) = (push!(r.output, name => field); nothing)

"""
    restart_data!(region, name, field; oriented=false)

Marks `field` (or a tuple of arrays) as state `region` carries from one step to the next, under `name`:
`snapshot` copies it and `restore!` puts it back. The cell and face fields of the region are restart
data already; a component marks what else it cannot rebuild (a face flux, the running mean of a monitor).
`oriented=true` for a face flux: its sign follows the face, so a file that reverses the face negates it.
Until models declare their fields (stage 7a) the algorithm that allocates such a field marks it.
"""
function restart_data!(r::Region, name::Symbol, field; oriented=false)
    i = findfirst(p -> p.first === name, r.restart)
    taken = !isnothing(i) && r.restart[i].second !== field || haskey(r.fields, name) && r.fields[name] !== field
    taken && throw(ArgumentError("restart data $name: the region has another field of that name; give this one another name"))
    isnothing(i) && push!(r.restart, name => field)
    oriented && !any(x -> x === field, r.fluxes) && push!(r.fluxes, field)
    nothing
end
restart_data!(::Nothing, name, field; oriented=false) = nothing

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
shared_field(r::Region, name::Symbol) = (i = findfirst(p -> p.first === name, r.shared); isnothing(i) ? nothing : r.shared[i].second)

# a registry entry by name: a field of the region, one shared with it or state marked with restart_data!; else nothing
lookup(region, name) = haskey(region.fields, name) ? region.fields[name] :
    something(shared_field(region, name), restart_field(region, name), Some(nothing))
registry_names(r::Region) = unique((keys(r.fields)..., first.(r.shared)..., first.(r.restart)...))

# NEW SECTION. User sources

# what the face-flux ddt correction of the equation of `name` reads beyond its unknown, declared by the flow model:
# `(; face_density)` or `(; volume_flux)`, `(;)` for none, `nothing` for no correction; with the `memory` asked, or the model's
ddt_correction_of(models, name, memory) = nothing

# the sources the case gives (`Physics(sources=...)`), field name => tuple
case_sources(models) = (;)

# the keys of `sources` an equation of `name` takes: its own and, for the pressure of a flow, `continuity`
source_keys(models, name) = (name,)

# the sources a given source implies for the equation of `name` (a rotating zone: the rothalpy work on the energy)
implied_sources(src, models, name) = ()

# the user sources of `name`, taken by the equation (or operation) that solves it, and those other sources imply
function user_sources(r::Region, name::Symbol)
    given = case_sources(r.models)
    keys = filter(k -> haskey(given, k) && !isempty(given[k]), source_keys(r.models, name))
    union!(r.sourced, keys)
    (Tuple(s for k ∈ keys for s ∈ given[k])...,
        Tuple(i for ss ∈ values(given) for s ∈ ss for i ∈ implied_sources(s, r.models, name))...)
end

# NEW SECTION. Moving frames

# whether a source moves the frame of its cells (a rotating zone); frame_flux! adds its face flux
moves_frame(src) = false
function frame_flux! end
# whether a source of the region's models moves a frame
moving_frame(r) = any(moves_frame, Iterators.flatten(values(case_sources(r.models))))

"""
    frame_flux(region)

The face flux of the frame velocity, `(Ω × r_f)·S_f` on the faces of a rotating zone (a face of the zone when either of
its cells is), which `flux!` subtracts so that face fluxes are relative to the frame; `nothing` without a moving frame.
"""
function frame_flux(r::Region)
    srcs = Tuple(s for ss ∈ values(case_sources(r.models)) for s ∈ ss if moves_frame(s))
    isempty(srcs) && return nothing
    get!(r.bound, (:frame_flux,)) do
        mesh = region_mesh(r)
        flux = FaceScalarField(mesh)
        on_geometry!(r, () -> (fill!(flux.values, 0); foreach(s -> frame_flux!(flux, s, mesh), srcs)))
        flux
    end
end
frame_flux(::Nothing) = nothing
user_sources(::Nothing, name) = ()

# every field given sources has an equation that took them
function check_sources(r::Region)
    solved = unique(e.name for e ∈ r.equations if hasproperty(e, :name))
    # a source moving the frame of its cells binds the frame flux once a velocity flux reads it
    moving_frame(r) && !haskey(r.bound, (:frame_flux,)) &&
        throw(ArgumentError("a rotating zone needs face fluxes relative to its frame, which this algorithm does not " *
            "form: use SIMPLE, PISO, CSIMPLE or CPISO"))
    for (n, s) ∈ pairs(case_sources(r.models))
        isempty(s) || n ∈ r.sourced || throw(ArgumentError("sources given for `$n`, which no equation of the case solves; " *
            "the solved fields are " * join(solved, ", ")))
    end
end

# NEW SECTION. Fields carried from step to step

_carried(::Union{ScalarField,VectorField,TensorField,SymmetricTensorField,FaceScalarField,FaceVectorField}) = true
_carried(_) = false

"""
    state_fields(region)

`name => field` pairs of every field `region` carries from one step to the next: its cell and face fields, the
restart data marked with `restart_data!`, then each field the driver keeps old levels of and those
levels (`<name>_0`, `<name>_0_0`), and the values of the last solve of a midpoint scheme (`<name>_solved`). A field that is not the region's takes the name it has in the parts of the
algorithm or model that made it (`name_parts!`), or else `level<i>`, its place in the list.
"""
function state_fields(r::Region)
    list = Pair{Symbol,Any}[n => f for (n, f) ∈ pairs(r.fields) if _carried(f)]
    known(f) = findfirst(p -> p.second === f, list)
    taken(name) = any(p -> p.first === name, list)
    add!(name, f) = (isnothing(known(f)) && push!(list, (taken(name) ? Symbol(:level, length(list) + 1) : name) => f); list[known(f)].first)
    # a cell or face field marked as restart data takes that name: the face flux is `phi`, as in OpenFOAM's files
    foreach(((n, f),) -> (i = known(f); isnothing(i) ? push!(list, n => f) : (list[i] = n => f)), r.restart)
    for (kept, suffix) ∈ ((r.old_levels, :_0), (r.solved, :_solved)), (f, o) ∈ kept
        i = findfirst(p -> p.second === f, r.names)
        name = add!(isnothing(i) ? Symbol(:level, length(list) + 1) : r.names[i].first, f)
        add!(Symbol(name, suffix), o)
    end
    list
end

# names the fields of `parts` (a gradient by its result), each by its key, unless the field or the name is taken
function name_parts!(r::Region, parts::NamedTuple)
    for (n, v) ∈ pairs(parts)
        f = hasproperty(v, :result) && getproperty(v, :result) isa AbstractField ? v.result : v
        f isa AbstractField && !any(p -> p.second === f || p.first === n, r.names) && push!(r.names, n => f)
    end
    nothing
end

# output! and restart_data! stay unexported: framework hooks

# the mesh and clock of an object bound with `region=`; outside a region, a clock at time zero
region_mesh(r::Region) = mesh(r)
region_mesh(::Nothing) = throw(ArgumentError("give `region=` or `mesh=`"))
region_clock(r::Region, mesh) = r.clock
region_clock(::Nothing, mesh) = Clock(float_type(mesh))
# the cell view of the face coefficient `face` declared on `region`, if any
function declared_view(r::Region, face)
    i = findlast(p -> p.first === face, r.views)
    i === nothing ? nothing : r.views[i].second
end
declared_view(::Nothing, face) = nothing
# an equation bound with `region=` is logged by the run of that region
register!(r::Region, e::AbstractBoundEquation) = (push!(r.equations, e); nothing)
register!(::Nothing, e) = nothing

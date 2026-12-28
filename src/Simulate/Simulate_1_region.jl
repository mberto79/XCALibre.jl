export Region, field_units, NotAMeshError, AbstractBoundEquation, on_geometry!, cell_view!, old

# supertype of the bound equations a region logs
abstract type AbstractBoundEquation end

# the outer pass being solved, of those of the step
mutable struct Passes
    current::Int
    last::Int
end
Passes() = Passes(1, 1)

# a field registered by name: written with the results (role `:output`), carried from step to step (`:restart`), offered to
# the models (`:shared`) or a part of an algorithm or model, named for the checkpoint (`:part`)
struct Entry
    role::Symbol
    name::Symbol
    field::Any
    oriented::Bool # a face flux: its sign follows the face
end
struct Register
    entries::Vector{Entry}
    declared::Dict{Symbol,Union{FieldSpec,ScalarSpec,PatchFieldSpec}} # the declaration of each field of a model or monitor
    given::Set{Symbol} # fields with an initial value from the case: their derived! is skipped at start-up
    sourced::Set{Symbol} # fields whose user sources an equation took at bind
end
Register() = Register(Entry[], Dict{Symbol,Union{FieldSpec,ScalarSpec,PatchFieldSpec}}(), Set{Symbol}(), Set{Symbol}())

# mutable: passed by reference, like Bound (inline copies slow native compilation)
"""
    Region{D,C}

One region of a simulation: `name`, its `domain` (today a mesh) and the simulation's `clock`,
the fields by name, the numerics (schemes, solver settings, boundary conditions), its time `scheme` and the models. Code reaches
the mesh through `mesh(region)` and the domain through `domain(region)`. Objects bound with
`region=` take its mesh and clock; equations bound so are logged by the run.
"""
mutable struct Region{D<:AbstractDomain,C<:Clock,F<:NamedTuple,N,M,S}
    const name::Symbol
    const domain::D
    const clock::C
    const fields::F
    const numerics::N
    const models::M
    const scheme::S # the time scheme, or the explicit integrator; `SteadyState()` without a time history
    const register::Register # what its parts register by name
    const cache::IdDict{Any,Any} # key => object made once: bound gradients and views, cell views, work arrays
    const refresh::Vector{Function} # run after update_geometry!, registered by on_geometry!
    const equations::Vector{AbstractBoundEquation} # bound with region=, in order: the run log's equations
    const history::TimeHistory # what its equations carry from step to step
    const passes::Passes
    const prepared::Track # its writes count what the boundary conditions were prepared from
    const default_schemes::Dict{Symbol,Schemes} # those of the algorithm and models, where the case gives none
end
# `sides`: those of the interfaces the region is on; `values`: what its models own that is not a field, by name
function Region(name, domain, clock, fields, numerics, models=nothing; scheme=SteadyState(), sides=(), values=(;))
    r = Region(name, domain, clock, fields, _specialised(numerics, merge(fields, values), domain, models, sides), models, scheme,
        Register(), IdDict{Any,Any}(), Function[], AbstractBoundEquation[], TimeHistory(), Passes(), Track(), Dict{Symbol,Schemes}())
    foreach((n, v) -> share!(r, n, v), keys(values), Tuple(values))
    r
end
nonvalue(@nospecialize(T::Type{<:Region})) = true

"""
    first_pass(region), last_pass(region)
    first_pass(solver), last_pass(solver)

Whether the current outer pass is the first or the last of the time step (both with one pass).
"""
first_pass(r::Region) = r.passes.current == 1
last_pass(r::Region) = r.passes.current == r.passes.last

"""
    field_units(region, name)
    field_units(region, φ)

The SI dimensions the field `name` (or the field `φ`) of `region` is declared with (`FieldSpec(...; units)`), or
`nothing`.
"""
field_units(r::Region, n::Symbol) = (s = get(r.register.declared, n, nothing); s isa FieldSpec ? s.units : nothing)
field_units(r::Region, φ::AbstractField) = (n = registered_name(r, φ); isnothing(n) ? nothing : field_units(r, n))
# the name of a field of the region or one shared with it; a constant is a value, so only a field with storage is found by identity
function registered_name(r::Region, φ)
    isbits(φ) && return nothing
    i = findfirst(e -> e.role === :shared && e.field === φ, r.register.entries)
    something(findfirst(f -> f === φ, r.fields), isnothing(i) ? nothing : r.register.entries[i].name, Some(nothing))
end
# each field's boundary conditions in its element type with their data, the fields found by name
_specialised(numerics, fields, mesh, models, sides) = hasproperty(numerics, :boundaries) && numerics.boundaries isa NamedTuple ?
    (@set numerics.boundaries = specialise(_bound_data(numerics.boundaries, fields, mesh, models, sides), fields, mesh)) : numerics
# a region without fields (a force or wall-shear query) binds no boundary data
_bound_data(bcs, fields, mesh, models, sides) = isempty(fields) ? bcs : bind_data(bcs, fields, mesh, models; sides)

region_boundaries(r::Region) = hasproperty(r.numerics, :boundaries) ? r.numerics.boundaries : nothing
prepare_boundaries!(r::Region) = (prepare_boundaries!(region_boundaries(r), r.domain, r.clock); boundary_data_changed!(r))
# what the conditions hold beside fields was written: the values made from them follow
boundary_data_changed!(r::Region) = (r.prepared.writes += 1; nothing)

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
# a field on the mesh of a region
for F ∈ (:ScalarField, :VectorField, :TensorField, :SymmetricTensorField, :FaceScalarField, :FaceVectorField)
    @eval Fields.$F(r::Region) = $F(mesh(r))
end

exchange!(r::Region, x) = exchange!(mesh(r), x)
owned(r::Region, φ) = owned(mesh(r), φ)

"""
    cell_view!(region, face, cell)

Declares `cell` as the cell view of the face coefficient `face` on `region`: a `ViscousStress(face, U)`
bound in this region reads it on interior faces.
"""
cell_view!(r::Region, face, cell) = (r.cache[(:cell_view, face)] = cell; r)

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
pooled(make, r::Region, key) = get!(make, r.cache, key)
pooled(make, ::Nothing, key) = make()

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
old(r::Region, φ, k::Integer=1) = old(r.history, φ, k)
old(φ::AbstractField, k::Integer=1) = (r = BINDING[]; r isa Region || throw(ArgumentError(
    "old(φ) is written in a setup, which binds it to the region of the simulation; elsewhere give the region, old(region, φ)")); old(r, φ, k))
# the rate a Time term keeps under its scheme (restart data `name`), and the source array its assembly reads
keep_rate!(r::Region, name::Symbol, phi, rho, rate, source; oriented=false) =
    (restart_data!(r, name, rate; oriented); keep_rate!(r.history, phi, rho, rate, source))

# the mesh and clock of an object bound with `region=`; outside a region, a clock at time zero
region_mesh(r::Region) = mesh(r)
region_mesh(::Nothing) = throw(ArgumentError("give `region=` or `mesh=`"))
region_clock(r::Region, mesh) = r.clock
region_clock(::Nothing, mesh) = Clock(float_type(mesh))
# the cell view of the face coefficient `face` declared on `region`, if any
declared_view(r::Region, face) = get(r.cache, (:cell_view, face), nothing)
declared_view(::Nothing, face) = nothing
# an equation bound with `region=` is logged by the run of that region
register!(r::Region, e::AbstractBoundEquation) = (push!(r.equations, e); nothing)
register!(::Nothing, e) = nothing

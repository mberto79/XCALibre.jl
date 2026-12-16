export Region, NotAMeshError, AbstractBoundEquation, on_geometry!, on_step_end!, cell_view!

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
    step_end::Vector{Function} # run after the last pass of each step, registered by on_step_end!
end
Region(name, domain, clock, fields, numerics, models=nothing) =
    Region(name, domain, clock, fields, numerics, models, Pair[], Function[], AbstractBoundEquation[], Function[])
nonvalue(@nospecialize(T::Type{<:Region})) = true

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

Registers `f()` with `region`, to run after `update_geometry!` recomputes its mesh geometry: `f`
recomputes data derived from the geometry and kept between steps (wall distance, gravity height,
zone masks). With `region = nothing` (an object made outside a simulation) it does nothing.
"""
on_geometry!(r::Region, f) = (push!(r.refresh, f); nothing)
on_geometry!(::Nothing, f) = nothing

"""
    on_step_end!(region, f)

Registers `f()` with `region`, to run after the last outer pass of each step (the face velocity
`Uf` is made current there). With `region = nothing` it does nothing.
"""
on_step_end!(r::Region, f) = (push!(r.step_end, f); nothing)
on_step_end!(::Nothing, f) = nothing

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

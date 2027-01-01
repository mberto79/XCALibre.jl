# the contract functions stay unexported, as those of the algorithms
export AbstractInterfaceLaw

# NEW SECTION: the contract of an interface law

"""
    AbstractInterfaceLaw

Supertype of the laws of an `Interface` (`ConjugateHeat()`): what two patches of two regions exchange and the condition
each side takes from it. A law implements (from `XCALibre.Simulate`; import them to add methods):

- `coupled_fields(law)`: required. The fields whose condition on both patches is the law's, `(:T,)`; or
  `coupled_fields(law, model)` where they depend on the `Physics` of the region.
- `@maths boundary_law((; names...)::MyLaw, side) = response`: required. The response of the coupled field at a face of the patch, a
  `BoundaryResponse` (`Mixed`, `Value`, ...), written as the law of a boundary condition ([`boundary_law`](@ref)): the names are the parameters of
  the law, fields of the region of that side and the geometry of the face, and `other` holds what the other side sends, `other.h`.
- `sends(law)`, or `sends(law, side)`: the names of what each side gives the other per face, `(:h, :T)`, and
  `@maths sent((; names...)::MyLaw, side) = (; h, T)`: their values, a `NamedTuple`. Default: nothing sent.
- `@maths coupled_flux((; names...)::MyLaw, side)`: required. The flux per unit area through a face into the region of the side, as the
  equation of the region takes it: at convergence the fluxes of the two sides cancel. `flux_name(law, side)`: optional,
  its name in the balance and at a port (`:flux`), `nothing` for a field without one.
- `@maths implicit_exchange((; names...)::MyLaw, side)`: optional. What `Monolithic` needs to solve the coupled field of the two
  regions together: `(; slope, response)`, the change of the flux `boundary_law` gives this side with the field of the other
  (`∂q₁/∂T₂`), and that of what this side sends with the unknown of its own equation (`∂T/∂φ`, one where the field
  is the unknown). Without it the field is exchanged between the solves of the two regions.
- `@maths flux_scale((; names...)::MyLaw, side)`: optional. A flux per unit area below which the imbalance does not count (`0`).
- `imbalance(law, sums)`: optional. The measure `rtol` tests, from the sums over the interface of `|q₁ + q₂|A`, `|q₁|A`,
  `|q₂|A` and `q_ref A` (the first over the largest of the others).
- `bind_side(law, side, model, patch)`: optional. The law with what a side takes from the parts of its region (a
  material law); an error where it cannot couple them. `patch` has `centres`, `normals` and `areas`.
- `acts_as_wall(law, side)`: optional. Whether its condition of the velocity is that of a wall (`false`).
- `maps(law)`: optional. The maps it works with, `(Averaged,)` for a law between a patch and a port only. Default: any.
- `checkpoint_state(law)`, `restore_state!(law, data)`: optional. State of the law between passes (an acceleration).

`side` is a `Side{k,name}`: `k` is 1 or 2, in the order of the `Interface`, and `name` the coupled field as the region solves
it. The side of a component is a `PortSide{k,name}`, with `name` that of the patch. It has no faces: the patch reads there
the numbers the component set under the names of `sends(law, side)`. For a port a law may also define:

- `needs(law, side)`: the names a component must set. Default: all that are sent.
- `starts_from(law, name)`: the field whose average on the patch a value starts from, `:T` for a total temperature.
  Default: the field of its name; zero where the region has none.
- `port_flux(law, side, given, taken)`: the flux through the port as the component has it, from what it set (`nothing` where
  it did not) and the fluxes it read. Default: the one it read.

A side may be the whole region of a film, `:film` (its surface) or `:film => :underside`, whose cells are then the faces. It has no
condition: `receivers(law, side, fields)` names the cell fields of its region that take what the other side sends,
`(; h=fields.h_gas.values)`, from which its equations make their sources. `sent` and `coupled_flux` are as on a patch.

`XCALibre.Testing.test_interface` checks a law.
"""
abstract type AbstractInterfaceLaw end

struct Side{K,name} <: AbstractSide end
struct PortSide{K,name} <: AbstractSide end
Adapt.adapt_structure(to, s::Union{Side,PortSide}) = s

function coupled_fields end
coupled_fields(law, model) = coupled_fields(law)
function coupled_flux end
flux_name(law, side) = :flux
sends(law) = ()
sends(law, side) = sends(law)
sent(law, side, here) = (;)
flux_scale(law, side, here) = zero(here.face.area)
implicit_exchange(law, side, here) = nothing
imbalance(law, sums) = first(sums)/max(sums[2], sums[3], sums[4], floatmin(eltype(sums)))
bind_side(law, side, model, patch) = law
acts_as_wall(law, side) = false
maps(law) = (Any,)
function receivers end
needs(law, side) = sends(law, side)
starts_from(law, name) = name
port_flux(law, ::PortSide{K,name}, given, taken) where {K,name} = taken[flux_name(law, Side{K,name}())]

contract(::Type{<:AbstractInterfaceLaw}) = (required=(coupled_fields, boundary_law, coupled_flux),
    optional=(sends, sent, flux_name, implicit_exchange, flux_scale, imbalance, bind_side, acts_as_wall, receivers, maps, needs, starts_from, port_flux,
    checkpoint_state, restore_state!))

# NEW SECTION: the condition of a coupled field

# the condition the law of an interface gives a field on one of its patches
struct InterfaceCondition{P,L,S,N} <: AbstractBoundary
    patch::P
    law::L
    side::S
    received::Val{N} # the names the other side sends
end
# the coupled field too, which a law written for any of them finds by the name in its side
function Discretise.condition_reads(bc::InterfaceCondition, known)
    name = coupled_name(bc.side)
    own = haskey(known, name) && !hasproperty(bc.law, name) ? NamedTuple{(name,)}((name,)) : (;)
    (; own..., Discretise.reads_of(bc, known, bc.side, acting(bc.law, bc.side))...)
end
coupled_name(::Union{Side{K,name},PortSide{K,name}}) where {K,name} = name
# the law whose functions a side runs, where a law is made of others
acting(law, side) = law
fields(bc::InterfaceCondition{<:Any,<:Any,<:Any,N}, patch) where N = (; other=NamedTuple{N}(map(_ -> face_array(patch), N)))
@inline boundary_law(bc::InterfaceCondition, here) = boundary_law(bc.law, bc.side, here)
iswall(bc::InterfaceCondition) = acts_as_wall(bc.law, bc.side)
impermeable(bc::InterfaceCondition) = iswall(bc)
@inline Discretise.share(bc::InterfaceCondition, r, face) = share(bc.law, bc.side, r, face)
@inline Discretise.share(law, side, r, face) = share(r, face)
gives_value(bc::InterfaceCondition) = gives_value(bc.law, bc.side)
gives_value(law, side) = false

# NEW SECTION: the two sides

# a coupled field on one side: its bound condition, what it sends, its fluxes and the law's scale of them, per face
struct CoupledField{B,S,V}
    condition::B
    out::S
    flux::V # into this region
    flux_other::V # into the other one
    scale::V
end
function CoupledField(bc::InterfaceCondition, mesh)
    patch, names = PatchView(mesh, bc), sends(bc.law, bc.side)
    CoupledField(bc, NamedTuple{names}(map(_ -> face_array(patch), names)), (face_array(patch) for _ ∈ 1:3)...)
end
has_flux(c::CoupledField) = !isnothing(flux_name(c.condition.law, c.condition.side))

# a patch of a region that something outside the region reads or writes, made before the region binds
abstract type RegionPatch end

# one side of an interface that is a patch; what the bind gives comes after
mutable struct InterfaceSide <: RegionPatch
    const interface::Symbol
    const index::Int # 1 or 2, in the order of the interface
    const region::Symbol
    const patch::Symbol
    const law::Any
    const position::Int # of the patch among those of its mesh, 0 for the surface of a film
    const faces::UnitRange{Int}
    const geometry::Any # the mesh that holds the faces, or SurfaceFaces
    const fields::NamedTuple # those of its region, by name
    const names::Tuple{Vararg{Symbol}} # the coupled fields as its region solves them
    const relax::Float64 # of the values that cross the interface
    const received::Vector{Pair{Symbol,Any}} # field => its values on the other side, asked for with other_side
    bound::Any # the Region
    const coupled::Vector{CoupledField} # one for each name
    conditions::Vector{InterfaceCondition} # those of the names on the surface of a film, which no field of its region holds
    map::Any # brings the values of the other side here
    fresh::Bool # nothing sent yet: the first values are taken as they are
    other::Any # an InterfaceSide or a Port
    function InterfaceSide(interface, index, region, patch, law, relax, mesh, fields, names)
        on_film = is_side(mesh, patch)
        on_film || patch ∉ (:surface, :underside) || !isnothing(boundary_index(mesh.boundaries, patch)) || throw(ArgumentError(
            "the interface $interface takes the region $region as a film: give it `domain=surface_mesh(mesh, patches...)`, or name a patch, `:$region => :patch`"))
        geometry, faces = on_film ? (SurfaceFaces(mesh, patch), 1:n_owned_cells(mesh)) : (mesh, patch_ids(mesh, patch))
        new(interface, index, region, patch, law, on_film ? 0 : something(boundary_index(mesh.boundaries, patch), 0), faces, geometry, fields,
            names, relax, Pair{Symbol,Any}[], nothing, CoupledField[], InterfaceCondition[], nothing, true, nothing)
    end
end
Base.show(io::IO, s::InterfaceSide) = print(io, "InterfaceSide(", s.interface, ", :", s.region, " => :", s.patch, ")")
place(s::InterfaceSide) = s.region => s.patch
on_film(s::InterfaceSide) = s.position == 0
on_film(s) = false
join_sides!(a, b) = (a.other = b; b.other = a; (a, b))
# the type of side `s` for the k-th field the law couples
side_type(s::InterfaceSide, k) = Side{s.index,s.names[k]}()

# the values another side sends of a field, on the faces of the patch of `bc`
function received!(sides, ::OtherSide{field,interface}, bc, mesh, label) where {field,interface}
    here = [s for s ∈ sides if s isa InterfaceSide && s.position == patch_index(bc) && (isnothing(interface) || s.interface === interface)]
    length(here) == 1 || throw(ArgumentError("$label reads other_side(:$field): " * (isempty(here) ?
        "its patch is on no interface" * (isnothing(interface) ? "" : " named $interface") :
        "its patch is on several interfaces, give one, `other_side(:$field; interface=:$(first(here).interface))`")))
    s = only(here)
    s.other isa InterfaceSide || throw(ArgumentError("$label reads other_side(:$field) across the interface " *
        "$(s.interface), whose other side is a port: a condition of its own there is the law of the interface"))
    haskey(s.other.fields, field) || throw(ArgumentError("$label reads other_side(:$field), not a field of the region " *
        "$(s.other.region); its fields are $(join(keys(s.other.fields), ", "))"))
    i = findfirst(p -> p.first === field, s.received)
    isnothing(i) || return s.received[i].second
    push!(s.received, field => patch_field(s.other.fields[field], PatchView(mesh, bc)))
    last(s.received).second
end
# the condition of the k-th field on the surface of a film: what its law reads of the region, and the fields of the region that take
# what the other side sends
function film_condition(s::InterfaceSide, k, law)
    side = side_type(s, k)
    bc = InterfaceCondition(BoundPatch(0, s.faces), law, side, Val(sends(law, side_type(s.other, k))))
    data = map(d -> s.fields[d], Discretise.condition_reads(bc, s.fields))
    @set bc.patch = BoundPatch(0, s.faces, (; data..., other=map(φ -> φ.values, receivers(law, side, s.fields))), patch_cells(s.geometry, s.faces))
end
# values like those of φ on the faces of a patch
patch_field(φ, patch) = throw(ArgumentError("other_side reads scalar and vector fields, not a $(nameof(typeof(φ)))"))
patch_field(φ::AbstractScalarField, patch) = ScalarField(face_array(patch))
patch_field(φ::AbstractVectorField, patch) = VectorField(ntuple(_ -> ScalarField(face_array(patch)), 3)...)

"""
    bind_interface!(a, b, how)

Binds the two sides of an interface, their regions bound: the maps between them (`how`: `Conformal()`) and the
conditions of the coupled fields.
"""
function bind_interface!(a::InterfaceSide, b::InterfaceSide, how)
    for s ∈ (a, b)
        s.map = face_map(how, s.geometry, s.faces, s.other.geometry, s.other.faces)
        append!(s.coupled, (CoupledField(condition_of(s, n), s.geometry) for n ∈ s.names))
    end
    check_given(a, b)
end

# what a law takes `on_patch` where a component gives it, one does on a side at least
function check_given(sides...)
    asked(c) = (n => name_of(d) for (n, d) ∈ pairs(Discretise.condition_reads(c.condition, (;))) if d isa OnPatch{<:Any,true})
    name_of(::OnPatch{name}) where name = name
    conditions = [c for s ∈ sides if s isa InterfaceSide for c ∈ s.coupled]
    for c ∈ conditions, (n, name) ∈ asked(c)
        any(c -> !isnothing(get(patch_data(c.condition), n, nothing)), conditions) || throw(ArgumentError("the law of the interface " *
            "$(patch_side(sides).interface) takes on_patch(:$name) (`extra_flux`), which no component of the simulation gives on its patches"))
    end
end

# the bound condition of field `name` on the side's patch
condition_of(s::InterfaceSide, name) = on_film(s) ? s.conditions[findfirst(==(name), s.names)] : _condition_of(s, name)
condition_of(s::RegionPatch, name) = _condition_of(s, name)
_condition_of(s, name) = only(filter(bc -> patch_index(bc) == s.position, region_boundaries(s.bound)[name]))

# NEW SECTION: values across

"""
    send!(side)

Gives the other side what the coupled fields and the `other_side` conditions there read: the values of this side as its
region now stands, and its fluxes. `send_initial!`: the same before the region starts, when its conditions cannot be read
yet: the values of the cells.
"""
send!(s::InterfaceSide) = (_send!(s, s.other, values_on_patch, s.fresh ? 1.0 : s.relax); s.fresh = false; nothing)
send_initial!(s::InterfaceSide) = (s.fresh = true; send_initial!(s, s.other))
send_initial!(s, other::InterfaceSide) = _send!(s, other, cells_on_patch, 1.0)
# each value moves the fraction `relax` of the way to its new one; a flux of the balance is not relaxed
function _send!(s, to::InterfaceSide, on_patch, relax)
    foreach(s.coupled, to.coupled) do c, d
        side_values!(c, s; at_foot=on_patch === values_on_patch)
        received = values(patch_data(d.condition).other)
        relaxed!(received, relax) do
            map_faces!((received..., d.flux_other), (values(c.out)..., c.flux), to.map)
        end
        on_film(to) && exchange!(to.bound, values(receivers(d.condition.law, d.condition.side, to.fields)))
    end
    foreach(((n, φ),) -> relaxed!(() -> map_faces!(φ, on_patch(s, n), to.map), arrays(φ), relax), to.received)
    boundary_data_changed!(to.bound)
end
# `f()` gives `xs` their new values
function relaxed!(f, xs, relax)
    old = relax == 1 ? () : map(copy, xs)
    f()
    foreach((x, x₀) -> isempty(x) || (r = eltype(x)(relax); x .= x₀ .+ r.*(x .- x₀)), xs, old)
end

# `at_foot`: the unknown and what derives from it at the foot of the normal in place of the cell centre
function side_values!((; condition, out, flux, scale), s; at_foot=true)
    (; faces, boundary_cellsID), time, name = s.geometry, s.bound.clock.time, coupled_name(condition.side)
    i0 = first(patch_faces(condition)) - 1
    ∇φ = on_film(s) || !at_foot ? nothing : correcting_gradient(s.bound, name)
    follow = filter(n -> first(face_source(s.bound.models, n)) === name, keys(patch_data(condition)))
    unknown, following = Val(name), Val(follow) # a kernel takes no Symbol
    isempty(flux) || foreach_face(flux) do i
        (; law, side) = condition
        here = with_foot(Here(BoundaryFace(faces, i + i0, boundary_cellsID[i+i0], i), patch_data(condition), time), ∇φ, unknown, following, law, side)
        _set_each!(values(out), values(sent(law, side, here)), i)
        isnothing(flux_name(law, side)) && return nothing
        flux[i] = coupled_flux(law, side, here)
        scale[i] = flux_scale(law, side, here)
        nothing
    end
end
# the unknown `name` at the foot of the normal in place of the cell centre, by the gradient `∇φ` that its own equation is corrected with, and the values
# that follow from it (the temperature of an enthalpy): what the two sides exchange is then the flux of both equations
@inline with_foot(here, ::Nothing, ::Val, ::Val, law, side) = here
@inline function with_foot(here, ∇φ, name::Val, ::Val{follow}, law, side) where follow
    (; face, data, time) = here
    step, slope = reconstruct(∇φ[face.cell], face.offset), _slope(implicit_exchange(law, side, here))
    Here(face, merge(data, NamedTuple{follow}(_moved(here, step, slope, name, map(Val, follow)...))), time)
end
@inline _moved(here, step, slope, name) = ()
@inline _moved(here, step, slope, name::Val{N}, ::Val{n}, rest...) where {N,n} =
    ((@inbounds here.data[n][here.face.cell]) + (n === N ? step : slope*step), _moved(here, step, slope, name, rest...)...)
@inline _slope(::Nothing) = false # of what follows from the unknown, by the unknown
@inline _slope(exchange) = exchange.response
# the gradient by which the equation of a field corrects its diffusion on non-orthogonal faces, `nothing` where it does not
function correcting_gradient(r, name)
    φ = get(r.fields, name, nothing)
    for e ∈ r.equations
        ∇φ = correcting_gradient(e, φ)
        isnothing(∇φ) || return ∇φ
    end
    nothing
end
correcting_gradient(::AbstractBoundEquation, φ) = nothing
@inline _set_each!(::Tuple{}, ::Tuple{}, i) = nothing
@inline _set_each!(a::Tuple, v::Tuple, i) = (@inbounds first(a)[i] = first(v); _set_each!(Base.tail(a), Base.tail(v), i))

# the values of field `name` at the faces of the side's patch
function values_on_patch(s::RegionPatch, name)
    solved, value = face_source(s.bound.models, name)
    bc = haskey(region_boundaries(s.bound), solved) ? condition_of(s, solved) : nothing
    _on_patch!(s, name, s.fields[solved], bc, value)
end
cells_on_patch(s::RegionPatch, name) = _on_patch!(s, name, s.fields[name], nothing, (φP, cell) -> φP)
function _on_patch!(s, name, φ, bc, value)
    r = s.bound
    φb = pooled(() -> patch_field(s.fields[name], PatchView(mesh(r), s.faces)), r, (:values_on_patch, s.patch, name))
    ∇φ = isnothing(bc) || of_faces(φ) ? nothing : correcting_gradient(r, first(face_source(s.bound.models, name)))
    _face_values!(φb, φ, ∇φ, bc, value, mesh(r), first(s.faces) - 1, r.clock.time)
    φb
end
of_faces(φ) = φ isa Union{FaceScalarField,FaceVectorField}
function _face_values!(φb, φ, ∇φ, bc, value, (; faces, boundary_cellsID), i0, time)
    length(φb) == 0 || foreach_face(φb) do i
        face = BoundaryFace(faces, i + i0, boundary_cellsID[i+i0], i)
        φb[i] = value(_face_value(bc, _at_foot(φ[_place(φ, face)], ∇φ, face), face, time), face.cell)
    end
end
@inline _at_foot(φP, ::Nothing, face) = φP
@inline _at_foot(φP, ∇φ, face) = at_foot(φP, ∇φ[face.cell], face)
@inline _place(φ, face) = face.cell
@inline _place(::Union{FaceScalarField,FaceVectorField}, face) = face.index
@inline _face_value(::Nothing, φP, face, time) = φP
@inline _face_value(bc, φP, face, time) = face_value(bc, respond(bc, face, time), φP, face)

"""
    face_source(models, name) -> (solved, value)

The field whose condition gives the boundary values of `name`, and `value(φ_f, cell)`, the value of `name` from its
face value: the energy variable for a temperature derived from it. Default: `name` itself.
"""
face_source(models, name) = name, (φf, cell) -> φf

"""
    map_faces!(to, from, map)

Takes the arrays `from` of the other patch to the arrays `to` of this one (`face_map`).
"""
function map_faces!(to, from, faces::FaceMap)
    a, b, source = arrays(to), arrays(from), faces.from
    isempty(source) || foreach_face(i -> _set_each!(a, map(x -> (@inbounds x[source[i]]), b), i), source)
end

# NEW SECTION: the exchange in the matrix

# what the unknown φ₂ of the other region adds to the equation of this one for a coupled field of `side`: Σ_f slope φ₂ over the
# faces of each cell, slope = ∂q₁/∂T₂ ∂T₂/∂φ₂ A
struct ImplicitExchange{S,U,V}
    side::S
    index::Int
    unknown::U # of the other region
    slope::V
    beyond::V # in the cells of the other patch, on its faces
    here::V # the same brought to this one
end
function ImplicitExchange(s::InterfaceSide, k)
    o = s.other
    array(s) = face_array(PatchView(s.geometry, s.faces))
    ImplicitExchange(s, k, o.fields[o.names[k]], array(s), array(o), array(s))
end
# whether the law of an interface has the exchange, both its sides regions
has_exchange(a::InterfaceSide, b::InterfaceSide, law) = _defines(implicit_exchange, law)
has_exchange(a, b, law) = false
_defines(f, law) = which(f, Tuple{typeof(law),Any,Any}) !== which(f, Tuple{Any,Any,Any})

function linearise!(x::ImplicitExchange)
    (; side, index, slope, beyond, here) = x
    _exchange_part!((q, face) -> q.slope*face.area, slope, side.coupled[index].condition, side)
    _exchange_part!((q, face) -> q.response, beyond, side.other.coupled[index].condition, side.other)
    map_faces!(here, beyond, side.map)
    slope .*= here
end
function _exchange_part!(f, to, condition, s)
    (; faces, boundary_cellsID), time = s.geometry, s.bound.clock.time
    i0 = first(patch_faces(condition)) - 1
    isempty(to) || foreach_face(to) do i
        (; law, side) = condition
        face = BoundaryFace(faces, i + i0, boundary_cellsID[i+i0], i)
        to[i] = f(implicit_exchange(law, side, Here(face, patch_data(condition), time)), face)
    end
end

function add_exchange!(b, (; side, index, unknown, slope, beyond, here)::ImplicitExchange, sign)
    cells, i0 = side.other.geometry.boundary_cellsID, first(side.other.faces) - 1
    isempty(beyond) || foreach_face(i -> beyond[i] = unknown[cells[i+i0]], beyond)
    map_faces!(here, beyond, side.map)
    add_patch_sum!(i -> sign*slope[i]*here[i], b, side.coupled[index].condition)
end

# NEW SECTION: state

# what a side read last and reads again as it sends: its conditions may give a value that follows the other side
_received(s::InterfaceSide) = [(a for c ∈ s.coupled for a ∈ values(patch_data(c.condition).other))..., (a for (_, φ) ∈ s.received for a ∈ arrays(φ))...]
_laws(sides) = (c.condition.law for s ∈ sides if s isa InterfaceSide for c ∈ s.coupled)

# the state of the coupling between the two sides: that of the law of each condition, the values last received
sides_state(sides) = (; laws=Tuple(checkpoint_state(l) for l ∈ _laws(sides)), ports=Tuple(checkpoint_state(s) for s ∈ sides if s isa Port),
    fresh=map(s -> s.fresh, sides), received=BinaryState([Array(a) for s ∈ sides for a ∈ _received(s)]))
function restore_sides!(sides, (; laws, ports, fresh, received))
    foreach(restore_state!, _laws(sides), laws)
    foreach(restore_state!, (s for s ∈ sides if s isa Port), ports)
    foreach((s, x) -> s.fresh = x, sides, fresh)
    foreach(copyto!, (a for s ∈ sides for a ∈ _received(s)), received[])
    foreach(resume!, sides)
end

# NEW SECTION: the balance of the fluxes

# each flux that crosses between the sides `a` and `b`: its name, those into the two sides, and the sums over the faces
# `imbalance` measures, Σ|q₁ + q₂|A, Σ|q₁|A, Σ|q₂|A and Σ q_ref A
flux_balance(a::InterfaceSide, b::InterfaceSide) = [flux_balance(a, c) for c ∈ a.coupled if has_flux(c)]
function flux_balance(s::InterfaceSide, (; condition, flux, flux_other, scale)::CoupledField)
    area, i0 = s.geometry.faces.area, first(s.faces) - 1
    sums = allreduce_sum(s.bound, patch_sum(s.faces, area) do f
        q, q_other = flux[f-i0], flux_other[f-i0]
        SVector(abs(q + q_other), abs(q), abs(q_other), scale[f-i0], q, q_other)*area[f]
    end)
    (name=flux_name(condition.law, condition.side), into=(Float64(sums[5]), Float64(sums[6])), sums)
end

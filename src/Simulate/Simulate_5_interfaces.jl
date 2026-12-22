# the contract functions stay unexported, as those of the algorithms
export AbstractInterfaceLaw

# NEW SECTION: the contract of an interface law

"""
    AbstractInterfaceLaw

Supertype of the laws of an `Interface` (`ConjugateHeat()`): what two patches of two regions exchange and the condition
each side takes from it. A law implements (from `XCALibre.Simulate`; import them to add methods):

- `coupled_fields(law)`: required. The fields whose condition on both patches is the law's, `(:T,)`.
- `boundary_laws(law, side, face, data)`: required. The response of the coupled field at `face` of the patch, a
  `BoundaryResponse` (`Mixed`, `Value`, ...).
- `sends(law)`: the names of what each side gives the other per face, `(:h, :T)`, and `sent(law, side, face, data)`: their
  values, a `NamedTuple`. The other side reads them as `data.other.h[face.patch_index]`. Default: nothing sent.
- `coupled_flux(law, side, face, data)`: required. The flux per unit area through `face` into its region, as the
  equation of the region takes it: at convergence the fluxes of the two sides cancel.
- `flux_scale(law, side, face, data)`: optional. A flux per unit area below which the imbalance does not count (`0`).
- `imbalance(law, sums)`: optional. The measure `rtol` tests, from the sums over the interface of `|q₁ + q₂|A`, `|q₁|A`,
  `|q₂|A` and `q_ref A` (the first over the largest of the others).
- `dependencies(law, side)`: optional. The fields of its region a side reads, as those of a boundary condition.
- `bind_side(law, side, model, patch)`: optional. The law with what a side takes from the parts of its region (a
  material law); an error where it cannot couple them. `patch` has `centres`, `normals` and `areas`.
- `checkpoint_state(law)`, `restore_state!(law, data)`: optional. State of the law between passes (an acceleration).

`side` is a `Side{k,name}`: `k` is 1 or 2, in the order of the `Interface`, and `name` the coupled field as the region solves
it. `XCALibre.Testing.test_interface` checks a law.
"""
abstract type AbstractInterfaceLaw end

struct Side{K,name} end
Adapt.adapt_structure(to, s::Side) = s

function coupled_fields end
function boundary_laws end
function coupled_flux end
sends(law) = ()
sent(law, side, face, data) = (;)
flux_scale(law, side, face, data) = zero(face.area)
imbalance(law, sums) = first(sums)/max(sums[2], sums[3], sums[4], floatmin(eltype(sums)))
dependencies(law::AbstractInterfaceLaw, side) = ()
bind_side(law, side, model, patch) = law

contract(::Type{<:AbstractInterfaceLaw}) = (required=(coupled_fields, boundary_laws, coupled_flux),
    optional=(sends, sent, flux_scale, imbalance, dependencies, bind_side, checkpoint_state, restore_state!))

# NEW SECTION: the condition of a coupled field

# the condition the law of an interface gives a field on one of its patches
struct InterfaceCondition{P,L,S} <: AbstractBoundary
    patch::P
    law::L
    side::S
end
dependencies(bc::InterfaceCondition) = dependencies(bc.law, bc.side)
setup(bc::InterfaceCondition, patch) = (; other=NamedTuple{sends(bc.law)}(map(_ -> face_array(patch), sends(bc.law))))
@inline boundary_law(bc::InterfaceCondition, face, data, step) = boundary_laws(bc.law, bc.side, face, data)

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
    patch = PatchView(mesh, bc)
    CoupledField(bc, map(_ -> face_array(patch), patch_data(bc).other), (face_array(patch) for _ ∈ 1:3)...)
end

# one side of an interface: a patch of a region, made before the region binds; what the bind gives comes after
mutable struct InterfaceSide
    const interface::Symbol
    const index::Int # 1 or 2, in the order of the interface
    const region::Symbol
    const patch::Symbol
    const law::Any
    const position::Int # of the patch among those of its mesh
    const faces::UnitRange{Int}
    const fields::NamedTuple # those of its region, by name
    const names::Vector{Symbol} # the coupled fields as its region solves them
    const received::Vector{Pair{Symbol,Any}} # field => its values on the other side, asked for with other_side
    bound::Any # the Region
    const coupled::Vector{CoupledField} # one for each name
    map::Any # brings the values of the other side here
    other::InterfaceSide
    InterfaceSide(interface, index, region, patch, law, mesh, fields) = new(interface, index, region, patch, law,
        something(boundary_index(mesh.boundaries, patch), 0), patch_ids(mesh, patch), fields, Symbol[], Pair{Symbol,Any}[], nothing, CoupledField[], nothing)
end
Base.show(io::IO, s::InterfaceSide) = print(io, "InterfaceSide(", s.interface, ", :", s.region, " => :", s.patch, ")")
join_sides!(a::InterfaceSide, b::InterfaceSide) = (a.other = b; b.other = a; (a, b))

# the values another side sends of a field, on the faces of the patch of `bc`
function received!(sides, d::OtherSide, bc, mesh, label)
    here = [s for s ∈ sides if s.position == patch_index(bc) && (isnothing(d.interface) || s.interface === d.interface)]
    length(here) == 1 || throw(ArgumentError("$label reads other_side(:$(d.field)): " * (isempty(here) ?
        "its patch is on no interface" * (isnothing(d.interface) ? "" : " named $(d.interface)") :
        "its patch is on several interfaces, give one, `other_side(:$(d.field); interface=:$(first(here).interface))`")))
    s = only(here)
    haskey(s.other.fields, d.field) || throw(ArgumentError("$label reads other_side(:$(d.field)), not a field of the region " *
        "$(s.other.region); its fields are $(join(keys(s.other.fields), ", "))"))
    i = findfirst(p -> p.first === d.field, s.received)
    isnothing(i) || return s.received[i].second
    push!(s.received, d.field => patch_field(s.other.fields[d.field], PatchView(mesh, bc)))
    last(s.received).second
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
        s.map = face_map(how, mesh(s.bound), s.faces, mesh(s.other.bound), s.other.faces)
        append!(s.coupled, (CoupledField(condition_of(s, n), mesh(s.bound)) for n ∈ s.names))
    end
end

# the bound condition of field `name` on the side's patch
condition_of(s::InterfaceSide, name) = only(filter(bc -> patch_index(bc) == s.position, region_boundaries(s.bound)[name]))

# NEW SECTION: values across

"""
    send!(side)

Gives the other side what the coupled fields and the `other_side` conditions there read: the values of this side as its
region now stands, and its fluxes. `send_initial!`: the same before the region starts, when its conditions cannot be read
yet: the values of the cells.
"""
send!(s::InterfaceSide) = _send!(s, values_on_patch)
send_initial!(s::InterfaceSide) = _send!(s, cells_on_patch)
function _send!(s, on_patch)
    to = s.other
    foreach(s.coupled, to.coupled) do c, d
        side_values!(c, mesh(s.bound))
        map_faces!((values(patch_data(d.condition).other)..., d.flux_other), (values(c.out)..., c.flux), to.map)
    end
    foreach(((n, φ),) -> map_faces!(φ, on_patch(s, n), to.map), to.received)
end

function side_values!((; condition, out, flux, scale), mesh)
    (; faces, boundary_cellsID) = mesh
    i0 = first(patch_faces(condition)) - 1
    isempty(flux) || foreach_face(flux) do i
        (; law, side) = condition
        face, data = BoundaryFace(faces, i + i0, boundary_cellsID[i+i0], i), patch_data(condition)
        _set_each!(values(out), values(sent(law, side, face, data)), i)
        flux[i] = coupled_flux(law, side, face, data)
        scale[i] = flux_scale(law, side, face, data)
    end
end
@inline _set_each!(::Tuple{}, ::Tuple{}, i) = nothing
@inline _set_each!(a::Tuple, v::Tuple, i) = (@inbounds first(a)[i] = first(v); _set_each!(Base.tail(a), Base.tail(v), i))

# the values of field `name` at the faces of the side's patch
function values_on_patch(s::InterfaceSide, name)
    solved, value = face_source(s.bound.models, name)
    bc = haskey(region_boundaries(s.bound), solved) ? condition_of(s, solved) : nothing
    _on_patch!(s, name, s.fields[solved], bc, value)
end
cells_on_patch(s::InterfaceSide, name) = _on_patch!(s, name, s.fields[name], nothing, (φP, cell) -> φP)
function _on_patch!(s, name, φ, bc, value)
    r = s.bound
    φb = pooled(() -> patch_field(s.fields[name], PatchView(mesh(r), s.faces)), r, (:values_on_patch, s.patch, name))
    _face_values!(φb, φ, bc, value, mesh(r), first(s.faces) - 1, r.clock.time)
    φb
end
function _face_values!(φb, φ, bc, value, (; faces, boundary_cellsID), i0, time)
    length(φb) == 0 || foreach_face(φb) do i
        face = BoundaryFace(faces, i + i0, boundary_cellsID[i+i0], i)
        φb[i] = value(_face_value(bc, φ[_place(φ, face)], face, time), face.cell)
    end
end
@inline _place(φ, face) = face.cell
@inline _place(::Union{FaceScalarField,FaceVectorField}, face) = face.index
@inline _face_value(::Nothing, φP, face, time) = φP
@inline _face_value(bc, φP, face, time) = face_value(bc, boundary_law(bc, face, patch_data(bc), (; time)), φP, face)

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

# NEW SECTION: state

# what a side read last and reads again as it sends: its conditions may give a value that follows the other side
_received(s::InterfaceSide) = [(a for c ∈ s.coupled for a ∈ values(patch_data(c.condition).other))..., (a for (_, φ) ∈ s.received for a ∈ arrays(φ))...]
_laws(sides) = (c.condition.law for s ∈ sides for c ∈ s.coupled)

# the state of the coupling between the two sides: that of the law of each condition, the values last received
sides_state(sides) = (; laws=Tuple(checkpoint_state(l) for l ∈ _laws(sides)),
    received=BinaryState([Array(a) for s ∈ sides for a ∈ _received(s)]))
function restore_sides!(sides, (; laws, received))
    foreach(restore_state!, _laws(sides), laws)
    foreach(copyto!, (a for s ∈ sides for a ∈ _received(s)), received[])
end

# NEW SECTION: the balance of the fluxes

# over the interface: Σ|q₁ + q₂|A, Σ|q₁|A, Σ|q₂|A, Σ q_ref A, Σ q₁A, Σ q₂A, with the fluxes into the two regions
function flux_sums(s::InterfaceSide, (; flux, flux_other, scale)::CoupledField)
    area, i0 = mesh(s.bound).faces.area, first(s.faces) - 1
    allreduce_sum(s.bound, patch_sum(s.faces, area) do f
        q, q_other = flux[f-i0], flux_other[f-i0]
        SVector(abs(q + q_other), abs(q), abs(q_other), scale[f-i0], q, q_other)*area[f]
    end)
end

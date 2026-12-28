export XCALibreUserFunctor, BoundaryResponse, Value, Gradient, Mixed, DiffusiveFlux, Tangential, Directed, LaggedValue
export boundary_law, face_value, normal_gradient, impermeable, upwind_biased, fixes_value, iswall, wall_patches, carries_shear, outflow, out_of_plane, connects, leaves_value, foam_patch_type

# NEW SECTION: responses

"""
    BoundaryResponse

What a boundary law states at a boundary face. The framework lowers each response into every
operator that meets the face (matrix rows, face values). The set is open: a new response type adds
its `lower` and `face_value` methods.
"""
abstract type BoundaryResponse end

"""
    Value(v)

The face value is `v` (a number, or an `SVector` on a vector field).
"""
struct Value{V} <: BoundaryResponse
    value::V
end

"""
    Gradient(g)

The normal gradient at the face is `g`; `Gradient(0)` is zero gradient.
"""
struct Gradient{G} <: BoundaryResponse
    g::G
end

"""
    Mixed(a, b, v)

Robin condition at the face, ``a φ_f + b ∂φ/∂n = v``: `Mixed(1, 0, v)` is a `Value`, `Mixed(0, 1, g)` a
`Gradient`. `v` may be a vector on a vector field.
"""
struct Mixed{T,V} <: BoundaryResponse
    a::T
    b::T
    v::V
end

"""
    DiffusiveFlux(q)

The flux of the diffusion term through the face is `q` per unit area, whatever the diffusivity.
"""
struct DiffusiveFlux{Q} <: BoundaryResponse
    q::Q
end

"""
    Tangential(uₙ=0)

On a vector field the face value is the owner value with the normal component `uₙ` in place of its own; on a scalar it
is the owner value, with an inflow treated explicitly.
"""
struct Tangential{T} <: BoundaryResponse
    uₙ::T
end
Tangential() = Tangential(false)

"""
    Directed(d)

On a vector field the face value has the direction `d` and the normal component of the owner value: a flow that enters under a
pressure.
"""
struct Directed{V} <: BoundaryResponse
    d::V
end

"""
    LaggedValue()

The face value is the owner value, fixed at assembly (deferred).
"""
struct LaggedValue <: BoundaryResponse end

# NEW SECTION: the face a law sees

# geometry read on demand from the mesh face arrays; `index` is the mesh face, `patch_index` its index on the patch
struct BoundaryFace{F,I,C,P}
    faces::F
    index::I
    cell::C
    patch_index::P
end

@inline function Base.getproperty(f::BoundaryFace, s::Symbol)
    s === :area && return @inbounds getfield(f, :faces).area[getfield(f, :index)]
    s === :delta && return @inbounds getfield(f, :faces).delta[getfield(f, :index)]
    s === :normal && return @inbounds getfield(f, :faces).normal[getfield(f, :index)]
    s === :centre && return @inbounds getfield(f, :faces).centre[getfield(f, :index)]
    getfield(f, s)
end

_float(face::BoundaryFace) = eltype(getfield(face, :faces).area)

# NEW SECTION: a law and what it names

# the face of a law, what the condition reads and keeps by name, and the time
struct Here{F,D,T}
    face::F
    data::D
    time::T
end

"""
    @maths boundary_law((; names...)::MyBC) = response

The law of a boundary condition at a face of its patch, a [`BoundaryResponse`](@ref) of numbers. The signature names what it uses, and each name stands for the value there:

- a parameter of the condition (a function of position, time and face index, `(x, t, i)`: its value at the face);
- a field of the region: `U` in the cell of the face, a field of the faces (`Uf`, `phif`) on it; `grad` and other formulas are no names;
- what the condition keeps (`fields(bc, patch)`);
- `normal` (out of the region), `centre`, `area` of the face, its distance `delta` to the centre of the cell, and `time`.

Required for every boundary condition (`check_bc`). `cell_source`, `cell_constraint` and `cell_value` are written the same way.

# Example
    # a total pressure
    @maths boundary_law((; U, p0)::TotalPressure) = Value(p0 - (U⋅U)/2)
"""
function boundary_law end
# the response of a condition at a face
@inline respond(bc, face, time) = boundary_law(bc, Here(face, patch_data(bc), time))

function ModelFramework.of_a_place((; f, args, options, names, T, body))
    hidden = !isempty(args) && ModelFramework._last_name(args) === :here ? [] : [:here]
    unpacked = (:($n = $(at)(self, here, $(Val(n)))) for n ∈ names if n ∉ (:self, :here))
    Expr(:call, f, options..., :(self::$T), args..., hidden...), Expr(:block, Expr(:meta, :inline), unpacked..., body)
end

# which patch of an interface, or of a component, a law is asked for
abstract type AbstractSide end
# parameters that name what another part of the case gives
abstract type Reference end

# what `name` stands for in a function of x, a condition or one of its parts: a parameter of x, what is read or kept, the place
@inline function at(x::X, here, name::Val{S}) where {X,S}
    own = hasfield(X, S)
    own && !(fieldtype(X, S) <: Union{Nothing,Reference}) && return given(getfield(x, S), here)
    has(here.data, name) ? there(getfield(here.data, S), here) : own ? nothing : place(here, name)
end
@inline has(::Nothing, name) = false
@inline has(::D, ::Val{S}) where {D<:NamedTuple,S} = hasfield(D, S)
"""
    XCALibreUserFunctor

Supertype of structs that are called as a function of position, time and the index of the face on its patch, `f(x, t, i)`, where a condition takes one.
"""
abstract type XCALibreUserFunctor end
# a parameter that is a function of position, time and the index of the face
@inline given(x, here) = x
@inline given(x::Base.IEEEFloat, here::Here) = _like(here.face.area, x)
@inline given(x::StaticArray, here::Here) = map(v -> given(v, here), x)
@inline _like(area::Base.IEEEFloat, x) = oftype(area, x)
@inline _like(area, x) = x # a mesh that carries derivatives
@inline given(f::Union{Function,XCALibreUserFunctor}, here::Here) = at_face(f, here)
@inline at_face(value::Union{Number,StaticArray}, here) = value
@inline at_face(f, here) = f(here.face.centre, here.time, here.face.patch_index)
# at the face: the value of its cell, of the face itself, or of the face in an array of the patch
@inline there(x, here::Here) = x
@inline there(φ::Union{AbstractField,Pointwise}, here::Here) = @inbounds φ[here.face.cell]
@inline there(φ::Union{FaceScalarField,FaceVectorField}, here::Here) = @inbounds φ[here.face.index]
@inline there(xs::AbstractVector, here::Here) = @inbounds xs[here.face.patch_index]
@inline there(x::StaticArray, here::Here) = x
@inline there(x::StaticVector, here::Here) = x
@inline there(v::NamedValue, here::Here) = v[]
@inline there(xs::NamedTuple, here::Here) = map(x -> there(x, here), xs)
const PLACE_NAMES = (:face, :time, :normal, :centre, :area, :delta, :patch_index)
@inline place(here::Here, ::Val{:face}) = here.face
@inline place(here::Here, ::Val{:time}) = here.time
for n ∈ PLACE_NAMES[3:end]
    @eval @inline place(here::Here, ::Val{$(QuoteNode(n))}) = here.face.$n
end
@inline place(here::Here, ::Val{S}) where S = _names_nothing(S)
@noinline _names_nothing(S) = throw(ArgumentError(string("a law reads `", S, "`, which is no parameter of the condition, no field it was bound to and nothing of the face")))

"""
    impermeable(bc)

`true` for a condition with no convective flux through its faces where it fixes the value (a wall
on the velocity).
"""
impermeable(bc) = false
impermeable(r::Tangential) = iszero(r.uₙ)

"""
    upwind_biased(scheme)

`true` for a convection scheme whose boundary faces take upwind values; `Linear` is the exception.
"""
upwind_biased(scheme) = true
upwind_biased(::Linear) = false

# component i of a boundary value; a number stands for every component
@inline pick(x::Number, i) = x
@inline pick(x::SVector, i) = x[i.value]
@inline pick(x::SVector, ::Nothing) = x
@inline expand(x::Number, φP::SVector) = zero(φP) .+ x
@inline expand(x, φP) = x

# NEW SECTION: lowering into the owner row
# (diagonal, right-hand side) of the owner row, in the operation order of the replaced bodies (bitwise)

# term level: Time and implicit sources take nothing at a boundary face
@inline lower(t::Operator, bc, r, face, i) = lower_term(t.type, t, bc, r, face, i)
@inline function lower_term(::Deferred, t, bc, r, face, i)
    t = unmarked(t)
    a, b = lower_term(t.type, t, bc, r, face, i)
    zero(a), b - a*owner(t.phi, face, i)
end
@inline lower_term(::Union{Time,Si}, t, bc, r, face, i) = (z = zero(_float(face)); (z, z))
@inline lower_term(::FaceFlux, t, bc, r, face, i) = (F = t.sign*(@inbounds t.flux[face.index]); (zero(F), -F))
@inline function lower_term(op::Laplacian, t, bc, r, face, i)
    a, b = lower(op, nothing, bc, r, face, t.sign, (@inbounds t.flux[face.index]), t.phi, i)
    a, _explicit_rhs(b, _explicit_sum(t.grad, t, bc, r, face), t.sign, i)
end

@inline _explicit_rhs(b, ::Nothing, σ, i) = b
@inline _explicit_rhs(b, flux, σ, i) = b - σ*pick(flux, i)

# the non-orthogonal correction stops at the boundary
@inline explicit_flux(::NonOrthogonal, t, bc, r, face) = nothing
# the cross diffusion reads the owner's gradient: K n - (n·K·n) n is tangential, so its normal part is not needed
@inline explicit_flux(p::CrossDiffusion, t, bc, r, face) =
    cross_diffusion((@inbounds p.K[face.index]), face.normal, (@inbounds p.grad[face.cell]), face.area)
# a prescribed flux is the whole of it
@inline explicit_flux(::CrossDiffusion, t, bc, ::DiffusiveFlux, face) = nothing
@inline explicit_flux(::TransposeStress, t, bc, ::DiffusiveFlux, face) = nothing
@inline explicit_flux(::ElasticRest, t, bc, ::DiffusiveFlux, face) = nothing
@inline explicit_flux(p::TransposeStress, t, bc, r, face) =
    ((@inbounds t.flux[face.index])*(dev2(_gradient_at(p.grad, t.phi, bc, r, face)')*face.normal))*face.area
@inline explicit_flux(p::ElasticRest, t, bc, r, face) = (f = face.index;
    elastic_rest(_gradient_at(p.grad, t.phi, bc, r, face), (@inbounds p.λ[f]), (@inbounds p.μ[f]), face.normal)*face.area)
# the cell gradient with the normal gradient of the law
@inline _gradient_at(∇U, U, bc, r, face) = (c = face.cell;
    _patch_gradient((@inbounds ∇U[c]), normal_gradient(bc, r, (@inbounds U[c]), face), face.normal))
@inline function lower_term(op::Divergence, t, bc, r, face, i)
    ϕ = t.sign*(@inbounds t.flux[face.index])
    bounded(op.scheme) ? lower_bounded(bc, r, face, ϕ, t.phi, i) :
        lower(op, op.scheme, bc, r, face, ϕ, t.phi, i)
end

# BC level: the defaults ignore the condition and the scheme
@inline lower(op::Laplacian, scheme, bc, r, face, σ, Γ, φ, i) = lower(op, r, face, σ, Γ, φ, i)
@inline lower(op::Divergence, scheme, bc, r, face, ϕ, φ, i) =
    (impermeable(bc) && r isa Value) ? (zero(ϕ), zero(ϕ)) : lower(op, r, face, ϕ, φ, i)

# Bounded(s): the boundary takes the bounded-upwind coefficients, -ϕ on the diagonal
@inline function lower_bounded(bc, r, face, ϕ, φ, i)
    impermeable(bc) && r isa Value && return (-ϕ, -ϕ*pick(r.value, i))
    a, b = lower(Divergence(Upwind()), Upwind(), bc, r, face, ϕ, φ, i)
    (a - ϕ, b)
end
@inline lower_bounded(bc, ::Tangential, face, ϕ, φ::AbstractScalarField, i) = (zero(ϕ), zero(ϕ))
@inline function lower_bounded(bc, r::Tangential, face, ϕ, U::AbstractVectorField, i)
    n = face.normal
    vn = ((@inbounds U[face.cell])⋅n - r.uₙ)*n
    (zero(ϕ), ϕ*pick(vn, i))
end

# owner-cell value (a component of a vector unknown when assembling one)
@inline owner(φ, face, i) = pick((@inbounds φ[face.cell]), i)

# response level: implicit diffusion, Γ the face diffusivity and σ the term's sign
@inline diffusive_coefficient(σ, Γ, face) = σ*(-(Γ*face.area/face.delta))
@inline function lower(::Laplacian, r::Value, face, σ, Γ, φ, i)
    ap = diffusive_coefficient(σ, Γ, face)
    ap, ap*pick(r.value, i)
end
@inline lower(::Laplacian, r::Gradient, face, σ, Γ, φ, i) = (zero(Γ), -σ*Γ*face.area*pick(r.g, i))
@inline lower(::Laplacian, r::DiffusiveFlux, face, σ, Γ, φ, i) = (zero(Γ), -σ*pick(r.q, i)*face.area)
@inline function lower(::Laplacian, ::LaggedValue, face, σ, Γ, φ, i)
    ap = diffusive_coefficient(σ, Γ, face)
    ap, ap*owner(φ, face, i)
end
@inline function lower(::Laplacian, r::Mixed, face, σ, Γ, φ, i)
    coeff = Γ*face.area/(r.a*face.delta + r.b)
    σ*(-coeff*r.a), σ*(-coeff*pick(r.v, i))
end
@inline lower(::Laplacian, ::Tangential, face, σ, Γ, φ::AbstractScalarField, i) = (zero(Γ), zero(Γ))
# full coefficient on the diagonal for dominance; the deferred face value cancels at convergence
@inline function lower(::Laplacian, r::Union{Tangential,Directed}, face, σ, Γ, U::AbstractVectorField, i)
    ap = diffusive_coefficient(σ, Γ, face)
    ap, ap*pick(face_value(r, (@inbounds U[face.cell]), face), i)
end

# response level: implicit convection, ϕ the face flux times the term's sign
@inline lower(::Divergence, r::Value, face, ϕ, φ, i) = (zero(ϕ), -ϕ*pick(r.value, i))
@inline lower(::Divergence, r::Gradient, face, ϕ, φ, i) = (ϕ, -pick(r.g, i)*ϕ*face.delta)
@inline function lower(::Divergence, r::Mixed, face, ϕ, φ, i)
    ap = ϕ/(r.a*face.delta + r.b)
    ap*r.b, -ap*pick(r.v, i)*face.delta
end
@inline lower(::Divergence, ::Union{DiffusiveFlux,LaggedValue}, face, ϕ, φ, i) = (ϕ, zero(ϕ))
@inline function lower(::Divergence, ::Tangential, face, ϕ, φ::AbstractScalarField, i)
    z = zero(ϕ)
    max(ϕ, z), -min(ϕ, z)*owner(φ, face, i)
end
@inline lower(::Divergence, r::Directed, face, ϕ, U::AbstractVectorField, i) =
    (zero(ϕ), -ϕ*pick(face_value(r, (@inbounds U[face.cell]), face), i))
# full coefficient on the diagonal on outflow, its deferred part cancels at convergence; an inflow explicit
@inline function lower(::Divergence, r::Tangential, face, ϕ, U::AbstractVectorField, i)
    UP = @inbounds U[face.cell]
    Ub, outflow, inflow = pick(face_value(r, UP, face), i), max(ϕ, zero(ϕ)), min(ϕ, zero(ϕ))
    outflow, -inflow*Ub - outflow*(Ub - pick(UP, i))
end

# NEW SECTION: face values

"""
    face_value(r::BoundaryResponse, φP, face)

The boundary face value of response `r`, with `φP` the owner-cell value.
"""
@inline face_value(r::Value, φP, face) = r.value
@inline face_value(r::Gradient, φP, face) = φP + face.delta*expand(r.g, φP)
@inline face_value(r::Mixed, φP, face) = (d = face.delta; (r.v*d + r.b*φP)/(r.a*d + r.b))
@inline face_value(::Union{DiffusiveFlux,LaggedValue}, φP, face) = φP
@inline face_value(::Tangential, φP::Number, face) = φP
@inline face_value(r::Tangential, UP::SVector, face) = tangential(UP, face.normal) + r.uₙ*face.normal
@inline face_value(r::Directed, UP, face) = (n = face.normal; (UP⋅n)/(r.d⋅n)*r.d)

# a condition may override the face value of its response
@inline face_value(bc, r, φP, face) = face_value(r, φP, face)

# conditions with a law: the face value of their response
@inline function boundary_interpolation!(BC::AbstractBoundary, phif, phi, faces, boundary_cellsID, time, fID)
    @inbounds begin
        cID = boundary_cellsID[fID]
        face = BoundaryFace(faces, fID, cID, fID - patch_faces(BC).start + 1)
        phif[fID] = face_value(BC, respond(BC, face, time), phi[cID], face)
    end
    nothing
end

# NEW SECTION: normal gradient and boundary flux

"""
    normal_gradient(r::BoundaryResponse, φP, face)

The normal gradient of the field at the face (velocity: wall shear, viscous stress, forces), with `φP`
the owner-cell value; `nothing` where the response gives none, so the owner-cell gradient is kept.
"""
@inline normal_gradient(r::Value, φP, face) = (convert(typeof(φP), r.value) - φP)/face.delta
@inline normal_gradient(r::Gradient, φP, face) = convert(typeof(φP), expand(r.g, φP))
@inline normal_gradient(r::Union{Mixed,Directed}, φP, face) = (face_value(r, φP, face) - φP)/face.delta
@inline normal_gradient(::LaggedValue, φP, face) = zero(φP)
@inline normal_gradient(::Tangential, φP::Number, face) = zero(φP)
@inline normal_gradient(r::Tangential, UP::SVector, face) = (n = face.normal; (r.uₙ - UP⋅n)*n/face.delta)
@inline normal_gradient(r, φP, face) = nothing
# a condition may override it, as for its face value
@inline normal_gradient(bc, r, φP, face) = normal_gradient(r, φP, face)

@inline _patch_gradient(Mc, ::Nothing, normal) = Mc
@inline _patch_gradient(Mc, sngrad, normal) = Mc + (sngrad - Mc*normal)*normal'

"""
    boundary_gradient(BC, Uc, Mc, faces, fID, time)

Velocity gradient on boundary face `fID` (`M[i,j] = ∂U_i/∂x_j`): the owner-cell gradient `Mc` with
its normal component replaced by the normal gradient of the velocity condition `BC` at `time`
from its boundary law (`normal_gradient`); `Mc` itself where the law gives none.
"""
@inline function boundary_gradient(BC, Uc, Mc, faces, fID, time)
    @inbounds face = BoundaryFace(faces, fID, faces.ownerCells[fID][1], fID - patch_faces(BC).start + 1)
    _patch_gradient(Mc, normal_gradient(BC, respond(BC, face, time), Uc, face), face.normal)
end

# the viscous stress per unit viscosity through boundary face `fID`, (M_b + dev2(M_bᵀ))·n: the Laplacian and transpose
# parts of the momentum boundary flux
@inline boundary_stress(BC, Uc, Mc, faces, fID, time) =
    (Mb = boundary_gradient(BC, Uc, Mc, faces, fID, time); n = faces.normal[fID]; traction(Mb*n, Mb, n))
# the viscous stress per unit viscosity on a face of normal n, ∇Un = ∇U·n given apart: a face may know it better than ∇U
@inline traction(∇Un, ∇U, n) = ∇Un + dev2(∇U')*n

"""
    leaves_value(bc)

`true` for a condition that gives a flux whose diffusivity it does not know, so that the value on its patch stays open: a
least-squares gradient leaves its faces out.
"""
leaves_value(bc) = false

"""
    iswall(bc)

`true` for a wall: wall distance and wall functions take its patches.
"""
iswall(bc) = false
# the names of the wall patches of the bound conditions `bcs`
wall_patches(bcs, mesh) = Tuple(get_boundaries(mesh.boundaries)[patch_index(bc)].name for bc ∈ bcs if iswall(bc))

"""
    carries_shear(bc)

`false` for a condition whose faces carry no wall shear (mirror, periodic and empty patches).
"""
carries_shear(bc) = true

"""
    outflow(bc)

`true` for a condition of the velocity whose patch the flow leaves through; a density-based flow that comes back in there is at rest.
"""
outflow(bc) = false

"""
    out_of_plane(bc)

`true` for the condition of the patches beside the plane of a two-dimensional case, which take no part in it.
"""
out_of_plane(bc) = false

"""
    connects(bc)

`true` for the marker of a patch whose faces the mesh connects (`connect`): the operators take the face pairs of
`mesh.connections` there, so it needs no `boundary_law`.
"""
connects(bc) = false
# the conditions whose laws give their faces
unconnected(bcs::Tuple) = filter(bc -> !connects(bc), bcs)

"""
    foam_patch_type(bc)

The OpenFOAM patch type of a field with condition `bc` in written cases (`:fixedValue` writes its value).
Default `:zeroGradient`.
"""
foam_patch_type(bc) = :zeroGradient

"""
    fixes_value(bc)

`true` for a condition that fixes the velocity normal to its faces; on a patch whose velocity condition
does not, a lagged pressure value adjusts the boundary mass flux.
"""
fixes_value(bc) = true
fixes_value(::AbstractNeumann) = false

# change of the face flux of an assembled Laplacian (σ, face diffusivity Γ) after its solve, φ_prev the
# cell values before it (kept only where a lagged value needs them); `nothing`: none
@inline function boundary_flux(r::Value, face, σ, Γ, φP, φ_prev, adjustable)
    ap = diffusive_coefficient(σ, Γ, face)
    ap*(φP - r.value)
end
@inline boundary_flux(r::Gradient, face, σ, Γ, φP, φ_prev, adjustable) = σ*(Γ*face.area*r.g)
@inline boundary_flux(r::DiffusiveFlux, face, σ, Γ, φP, φ_prev, adjustable) = σ*(r.q*face.area)
@inline function boundary_flux(r::Mixed, face, σ, Γ, φP, φ_prev, adjustable)
    coeff = Γ*face.area/(r.a*face.delta + r.b)
    σ*(-coeff)*(r.a*φP - r.v)
end
@inline function boundary_flux(::LaggedValue, face, σ, Γ, φP, φ_prev, adjustable)
    adjustable || return nothing
    ap = diffusive_coefficient(σ, Γ, face)
    ap*(φP - (@inbounds φ_prev[face.cell]))
end
@inline boundary_flux(r, face, σ, Γ, φP, φ_prev, adjustable) = nothing

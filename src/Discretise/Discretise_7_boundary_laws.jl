export BoundaryResponse, Value, Gradient, Mixed, DiffusiveFlux, Tangential, LaggedValue
export boundary_law, face_value, impermeable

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
    DiffusiveFlux(q)

The flux of the diffusion term through the face is `q` per unit area, whatever the diffusivity.
"""
struct DiffusiveFlux{Q} <: BoundaryResponse
    q::Q
end

"""
    Tangential()

On a vector field the face value is the owner value without its normal component; on a scalar it
is the owner value, with an inflow treated explicitly.
"""
struct Tangential <: BoundaryResponse end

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

"""
    boundary_law(bc, face, data, step) -> BoundaryResponse

The law of boundary condition `bc` at boundary face `face` (`face.index`, `face.cell`,
`face.patch_index`, `face.area`, `face.normal`, `face.centre`, `face.delta`); `step.time` is the
time. A condition without a law returns `nothing` and keeps its own matrix bodies.
"""
@inline boundary_law(bc, face, data, step) = nothing

"""
    impermeable(bc)

`true` for a condition with no convective flux through its faces where it fixes the value (a wall
on the velocity).
"""
impermeable(bc) = false

# component i of a boundary value; a number stands for every component
@inline pick(x::Number, i) = x
@inline pick(x::SVector, i) = x[i.value]
@inline pick(x::SVector, ::Nothing) = x

# NEW SECTION: lowering into the owner row
# Each method returns (diagonal, right-hand side) of the owner cell's row. The operation order of
# each method is that of the condition bodies it replaces, so the matrices are bitwise today's.

# term level: Time and implicit sources take nothing at a boundary face
@inline function lower(t::Operator, bc, r, face, i)
    T = _float(face)
    a, b = lower_term(t.type, t, bc, r, face, i)
    T(a), T(b)
end
@inline lower_term(::Union{Time,Si}, t, bc, r, face, i) = (z = zero(_float(face)); (z, z))
@inline lower_term(op::Laplacian, t, bc, r, face, i) =
    lower(op, nothing, bc, r, face, t.sign, (@inbounds t.flux[face.index]), t.phi, i)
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
@inline function lower_bounded(bc, ::Tangential, face, ϕ, U::AbstractVectorField, i)
    n = face.normal
    vn = ((@inbounds U[face.cell])⋅n)*n
    (zero(ϕ), ϕ*pick(vn, i))
end

# owner-cell value (a component of a vector unknown when assembling one)
@inline owner(φ, face, i) = pick((@inbounds φ[face.cell]), i)

# response level: implicit diffusion, Γ the face diffusivity and σ the term's sign
@inline function lower(::Laplacian, r::Value, face, σ, Γ, φ, i)
    ap = σ*(-(Γ*face.area/face.delta))
    ap, ap*pick(r.value, i)
end
@inline lower(::Laplacian, r::Gradient, face, σ, Γ, φ, i) = (zero(Γ), -σ*Γ*face.area*pick(r.g, i))
@inline lower(::Laplacian, r::DiffusiveFlux, face, σ, Γ, φ, i) = (zero(Γ), -σ*pick(r.q, i)*face.area)
@inline function lower(::Laplacian, ::LaggedValue, face, σ, Γ, φ, i)
    ap = σ*(-(Γ*face.area/face.delta))
    ap, ap*owner(φ, face, i)
end
@inline lower(::Laplacian, ::Tangential, face, σ, Γ, φ::AbstractScalarField, i) = (zero(Γ), zero(Γ))
# full coefficient on the diagonal for dominance; the deferred tangential value cancels at convergence
@inline function lower(::Laplacian, r::Tangential, face, σ, Γ, U::AbstractVectorField, i)
    ap = σ*(-(Γ*face.area/face.delta))
    ap, ap*pick(face_value(r, (@inbounds U[face.cell]), face), i)
end

# response level: implicit convection, ϕ the face flux times the term's sign
@inline lower(::Divergence, r::Value, face, ϕ, φ, i) = (zero(ϕ), -ϕ*pick(r.value, i))
@inline lower(::Divergence, r::Gradient, face, ϕ, φ, i) = (ϕ, -pick(r.g, i)*ϕ*face.delta)
@inline lower(::Divergence, ::Union{DiffusiveFlux,LaggedValue}, face, ϕ, φ, i) = (ϕ, zero(ϕ))
@inline function lower(::Divergence, ::Tangential, face, ϕ, φ::AbstractScalarField, i)
    z = zero(ϕ)
    max(ϕ, z), -min(ϕ, z)*owner(φ, face, i)
end
# own component implicit on outflow; the other components and an inflow explicit
@inline lower(::Divergence, ::Tangential, face, ϕ, U::AbstractVectorField, i) =
    _tangential_divergence(ϕ, (@inbounds U[face.cell]), face.normal, i)

# NEW SECTION: face values

"""
    face_value(r::BoundaryResponse, φP, face)

The boundary face value of response `r`, with `φP` the owner-cell value.
"""
@inline face_value(r::Value, φP, face) = r.value
@inline face_value(r::Gradient, φP, face) = φP + face.delta*r.g
@inline face_value(::Union{DiffusiveFlux,LaggedValue}, φP, face) = φP
@inline face_value(::Tangential, φP::Number, face) = φP
@inline face_value(::Tangential, UP::SVector, face) = (n = face.normal; UP - (UP⋅n)*n)

# conditions with a law: the face value of their response
@inline function boundary_interpolation!(BC::AbstractBoundary, phif, phi, faces, cells, boundary_cellsID, time, fID)
    @inbounds begin
        cID = boundary_cellsID[fID]
        face = BoundaryFace(faces, fID, cID, fID - BC.IDs_range.start + 1)
        phif[fID] = face_value(boundary_law(BC, face, nothing, (; time)), phi[cID], face)
    end
    nothing
end

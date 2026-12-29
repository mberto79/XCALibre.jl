export NormalGradient, ViscousTraction, StressFlux, by_condition

# NEW SECTION: normal gradient

"""
    NormalGradient(φf::FaceView)
    NormalGradient(J; region, bcs=())

`|S_f| ∂φ/∂n` at the faces along the cell centres, evaluated where it is read: `(φ_N - φ_P) gDiff` between two cells (the pairs of
connections too), and to the boundary value on a boundary face, that `interpolate!(φf)` or `grad!` last made. `J` is a face jump
or a [`corrected`](@ref) one with its non-orthogonal part. `bcs`: the conditions of the unknown, of which an `Empty` one
carries nothing.
"""
struct NormalGradient{J,C,FS,CS,G,B,S} <: AbstractScalarField
    jump::J
    connections::C
    faces::FS
    cells::CS
    gDiff::G
    boundary_cellsID::B
    closed::S # ranges of faces that carry none
end
NormalGradient(J, m::AbstractMesh, closed=()) = NormalGradient(J, m.connections, m.faces, m.cells, m.face_gDiff, m.boundary_cellsID, closed)
NormalGradient(J; region, bcs=()) = (m = region_mesh(region); NormalGradient(J, m, _unfitted_faces(bcs, m)))
NormalGradient(v::FaceView) = NormalGradient(FaceJump(v), v.mesh)
Adapt.@adapt_structure NormalGradient
read_ghosts!(mesh, g::NormalGradient) = read_ghosts!(mesh, g.jump)
Base.@propagate_inbounds function Base.getindex(g::NormalGradient, f::Integer)
    (; jump, connections, faces, cells, gDiff, boundary_cellsID, closed) = g
    if is_paired(connections.pair, f)
        s = pair_side(connections, faces, cells, boundary_cellsID, f)
        v = jump_flux(s.face, jump, gDiff)
        return s.owning ? v : -v
    end
    f > length(boundary_cellsID) && return jump_flux(OrientedFace(faces, cells, f, Int8(1)), jump, gDiff)
    v = jump_flux(BoundaryFace(faces, f, boundary_cellsID[f], nothing), jump, gDiff)
    _in(f, closed) ? zero(v) : v
end
Base.length(g::NormalGradient) = length(g.gDiff)
value_type(g::NormalGradient) = eltype(g.gDiff)

# NEW SECTION: the condition of a boundary face

# g(bc, i) for the condition in `bcs` whose patch holds boundary face f, i the face's index in the patch
@inline with_condition(g, ::Tuple{}, f) = nothing
@inline function with_condition(g, bcs::Tuple, f)
    (; start, stop) = patch_faces(first(bcs))
    start <= f <= stop ? g(first(bcs), f - start + 1) : with_condition(g, Base.tail(bcs), f)
end

"""
    by_condition(rule, bcs; region, inside)

A face field of the kind of condition: `rule(bc)` on the faces of the patch of each condition `bc` of `bcs`, `inside` on every face between two cells
(those of a connection too). For a formula that treats the patches apart: `@. F = free*F` with `free = by_condition(!fixes_value, bcs; region, inside=true)`.
"""
struct ByCondition{P<:Tuple,T} <: AbstractScalarField
    patches::P # (faces, value)
    inside::T
    n::Int
end
Adapt.@adapt_structure ByCondition
Base.length(b::ByCondition) = b.n
by_condition(rule, bcs; region=nothing, mesh=region_mesh(region), inside) =
    ByCondition(map(bc -> (patch_faces(bc), oftype(inside, rule(bc))), unconnected(bcs)), inside, length(mesh.faces))
@inline Base.getindex(b::ByCondition, f::Integer) = _of_patch(b.patches, f, b.inside)
@inline _of_patch(::Tuple{}, f, inside) = inside
@inline _of_patch(patches::Tuple, f, inside) = ((faces, x) = first(patches); first(faces) <= f <= last(faces) ? x : _of_patch(Base.tail(patches), f, inside))

# fixes_value of the condition in `bcs` on face f; true where there is none
@inline _fixes_value(bcs, f) = something(with_condition((bc, _) -> fixes_value(bc), bcs, f), true)

# NEW SECTION: the viscous stress on the boundary

"""
    ViscousTraction(∇U::Grad, μ)
    ViscousTraction(:U)

The viscous stress `μ (∇U + ∇Uᵀ - ⅔ tr(∇U) I)⋅n` on the boundary faces, that the momentum equation applies there: the gradient `∇U` of the cell, of which the
condition of the velocity gives the normal part. `μ` is a face field; zero where a condition carries no shear (`Slip`, `Symmetry`). Evaluated where it is
read; `refresh!` renews `∇U`. In a formula of names, `@field(ViscousTraction(:U)⋅:U)`, it is that of the flow with its eddy viscosity, in Pa.
"""
struct ViscousTraction{U,G,M,B,F,C} <: AbstractVectorField
    U::U
    ∇U::G
    μ::M
    bcs::B
    faces::F
    clock::C
end
ViscousTraction(∇U::Grad, μ) = ViscousTraction(∇U.field, ∇U, μ, unconnected(∇U.bcs), mesh(∇U).faces, ∇U.clock)
Adapt.@adapt_structure ViscousTraction
Base.@propagate_inbounds function Base.getindex((; U, ∇U, μ, bcs, faces, clock)::ViscousTraction, f::Integer)
    P = faces.ownerCells[f][1]
    τ = with_condition((bc, _) -> carries_shear(bc) ? μ[f]*boundary_stress(bc, U[P], ∇U[P], faces, f, clock.time) : zero(U[P]), bcs, f)
    something(τ, zero(U[P]))
end
Base.length(t::ViscousTraction) = length(t.faces.ownerCells)
value_type(t::ViscousTraction) = value_type(t.U)
refresh!(t::ViscousTraction) = refresh!(t.∇U)

"""
    StressFlux(stress, ∇U::Grad)

The force of the viscous stress through each face, out of its owner: of `stress`, the momentum's term bound (`bind_term`), as that equation takes it between
two cells, and its [`ViscousTraction`](@ref) times the area on the boundary. A formula of it is a flux: the work of the stress is `div(@field Uf ⋅ F)`.
"""
struct StressFlux{S,B,C,FS,CS,G,I} <: AbstractVectorField
    stress::S
    boundary::B
    connections::C
    faces::FS
    cells::CS
    gDiff::G
    boundary_cellsID::I
end
StressFlux(stress, ∇U::Grad) = (m = mesh(∇U); StressFlux(stress, ViscousTraction(∇U, stress.flux), m.connections, m.faces, m.cells, m.face_gDiff, m.boundary_cellsID))
Adapt.@adapt_structure StressFlux
read_ghosts!(mesh, F::StressFlux) = read_ghosts!(mesh, (F.stress.phi, F.stress.flux, F.stress.grad))
Base.@propagate_inbounds function Base.getindex((; stress, boundary, connections, faces, cells, gDiff, boundary_cellsID)::StressFlux, f::Integer)
    if is_paired(connections.pair, f)
        s = pair_side(connections, faces, cells, boundary_cellsID, f)
        F = to_side(s, stress.sign*face_flux(stress, s.face, gDiff))
        return s.owning ? F : -F
    end
    f > length(boundary_cellsID) ? stress.sign*face_flux(stress, OrientedFace(faces, cells, f, Int8(1)), gDiff) : boundary[f]*faces.area[f]
end
Base.length(F::StressFlux) = length(F.gDiff)
value_type(F::StressFlux) = eltype(F.gDiff)

export FaceJump, corrected

abstract type AbstractJump end

# the position, of a cell or of a face where it is read there
struct Centre{C,F} <: AbstractVectorField
    cells::C
    faces::F
end
Centre(mesh::AbstractMesh) = Centre(mesh.cells.centre, mesh.faces.centre)
Adapt.@adapt_structure Centre
Base.getindex(x::Centre, i::Integer) = x.cells[i]
Base.length(x::Centre) = length(x.cells)
value_type(x::Centre) = eltype(eltype(x.cells))

"""
    FaceJump(φ, φb)
    FaceJump(∇φ::Grad)
    FaceJump(φf::FaceView)

The jump of the cell field `φ` across each face: `φ_N - φ_P` between two cells (a connection takes the
cell across), `φb_f - φ_P` on a boundary face, `φb` holding the boundary face values. From a `Grad`
or a `FaceView` the boundary values are those it holds, computed again before they are read. A least-squares `Grad` of
a jump, `Grad(J; region, scheme=LeastSquares(), bcs)`, fits its cell gradient; with `bcs` the conditions of its unknown,
its empty patches carry no jump. [`NormalGradient`](@ref) gives its face flux.
"""
struct FaceJump{F,B,G} <: AbstractJump
    field::F
    boundary::B
    source::G
end
FaceJump(φ, φb) = FaceJump(φ, φb, nothing)
FaceJump(∇φ::Grad) = FaceJump(∇φ.field, ∇φ.buffer, ∇φ)
Adapt.adapt_structure(to, J::FaceJump) = FaceJump(adapt(to, J.field), adapt(to, J.boundary), nothing)

# the value of φ in the cell across a face, that of the position moved back across a connection
@inline beyond(φ, face) = φ[face.N]
@inline beyond(x::Centre, face) = x.cells[face.N]
@inline beyond(x::Centre, face::ConnectionFace) = x.cells[face.P] + face.dPN
@inline beyond(p::Pointwise, face) = p.f(_beyond(p.fields, face)...)
@inline _beyond(φs::Tuple, face) = (beyond(first(φs), face), _beyond(Base.tail(φs), face)...)
@inline _beyond(::Tuple{}, face) = ()

# across a face from its cell P to N; `boundary_jump` to the boundary value of a face of cell P
@inline jump(J::FaceJump, face) = beyond(J.field, face) - J.field[face.P]
@inline boundary_jump(J::FaceJump, fID, P) = J.boundary[fID] - J.field[P]

# boundary values read from a gradient's face buffer are refreshed with that gradient
refresh!(J::FaceJump) = (isnothing(J.source) || refresh!(J.source); nothing)

read_ghosts!(mesh, J::FaceJump) = read_ghosts!(mesh, J.field)

_grad_result(::AbstractJump, mesh) = VectorField(mesh)
face_work(region, ::AbstractJump, mesh=nothing) = nothing
# a jump's gradient takes the conditions of the unknown it balances only to find its empty patches
specialise(bcs::Tuple, ::AbstractJump, mesh, name=:field) = bcs
_grad!(grad::Grad{LeastSquares}, ::Nothing, J::AbstractJump, BCs, time) =
    (refresh!(J); _least_squares!(grad, J, _unfitted_faces(BCs, mesh(grad))))
# the faces a least-squares gradient leaves out: an empty patch carries no information, an open one no value
_unfitted_faces(bcs, mesh) = Tuple(patch_faces(bc) for bc ∈ bcs if out_of_plane(bc) || leaves_value(bc))
_open_faces(bcs, mesh) = ()
_open_faces(bcs::Tuple, mesh) = Tuple(patch_faces(bc) for bc ∈ bcs if leaves_value(bc))
_unfitted_faces(::CellsOnly, mesh) = (1:total_boundary_faces(mesh),)
_open_faces(bcs::CellsOnly, mesh) = _unfitted_faces(bcs, mesh)
_given(bcs) = bcs
_given(::CellsOnly) = ()

"""
    corrected(∇J::Grad)

The jump of `∇J` (its field's `FaceJump`, or the jump it fits) with its non-orthogonal correction: its [`NormalGradient`](@ref) adds
`A_f k_f⋅(∇J)_f` on faces between two cells, as a `Corrected()` Laplacian does.
"""
corrected(∇J::Grad) = CorrectedJump(jump_of(∇J), ∇J)
# the face jump a gradient fits, or that of its field
jump_of(∇J::Grad) = _jump_of(∇J.field, ∇J)
_jump_of(J::AbstractJump, ∇J) = J
_jump_of(φ, ∇φ) = FaceJump(∇φ)
struct CorrectedJump{J,G}
    jump::J
    grad::G
end
Adapt.@adapt_structure CorrectedJump
read_ghosts!(mesh, J::CorrectedJump) = read_ghosts!(mesh, (J.jump, J.grad))

# A_f ∂J/∂n on a face, over n⋅d as a Laplacian's implicit part, to the boundary value on a boundary face (`NormalGradient`)
@inline jump_flux(face, J, gDiff) = conductance(face, gDiff)*jump(J, face)
@inline jump_flux(face::BoundaryFace, J, gDiff) = gDiff[face.index]*boundary_jump(J, face.index, face.cell)
@inline jump_flux(face::BoundaryFace, J::CorrectedJump, gDiff) = jump_flux(face, J.jump, gDiff) # the correction stops at the boundary
@inline jump_flux(face, J::CorrectedJump, gDiff) = (flux = jump_flux(face, J.jump, gDiff); flux + nonorthogonal_flux(face, J.grad, one(flux)))

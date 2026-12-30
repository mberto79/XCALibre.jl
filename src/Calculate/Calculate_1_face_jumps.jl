export FaceJump, corrected

abstract type AbstractJump end

# g(bc, i) for the condition in `bcs` whose patch holds boundary face f, i the face's index in the patch
@inline with_condition(g, ::Tuple{}, f) = nothing
@inline function with_condition(g, bcs::Tuple, f)
    (; start, stop) = patch_faces(first(bcs))
    start <= f <= stop ? g(first(bcs), f - start + 1) : with_condition(g, Base.tail(bcs), f)
end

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
cell across), `φb_f - φ_P` on a boundary face, `φb` holding the boundary face values. `laws`, the [`PatchLaws`](@ref) of the field, give its normal gradient there. From a `Grad`
or a `FaceView` the boundary values are those it holds, computed again before they are read. A least-squares `Grad` of
a jump, `Grad(J; region, scheme=LeastSquares(), bcs)`, fits its cell gradient; with `bcs` the conditions of its unknown,
its empty patches carry no jump. [`NormalGradient`](@ref) gives its face flux.
"""
struct FaceJump{F,B,G,L} <: AbstractJump
    field::F
    boundary::B
    source::G
    laws::L
end
FaceJump(φ, φb, source=nothing; laws=nothing) = FaceJump(φ, φb, source, laws)
FaceJump(∇φ::Grad) = FaceJump(∇φ.field, ∇φ.buffer, ∇φ; laws=PatchLaws(∇φ.bcs, ∇φ.clock))
Adapt.adapt_structure(to, J::FaceJump) = FaceJump(adapt(to, J.field), adapt(to, J.boundary), nothing, adapt(to, J.laws))

"""
    PatchLaws(bcs, clock)

The laws of the conditions `bcs` of a field at the time of `clock`, for what reads more of a boundary face than its value; `nothing` where values are given in their place.
"""
struct PatchLaws{B<:Tuple,C}
    bcs::B
    clock::C
    PatchLaws(bcs::Tuple, clock) = (laws = unconnected(bcs); new{typeof(laws),typeof(clock)}(laws, clock))
end
PatchLaws(bcs, clock) = nothing
Adapt.@adapt_structure PatchLaws
# g(bc, r, face) of the condition at a boundary face, `nothing` without one
@inline at_law(g, ::Nothing, face) = nothing
@inline at_law(g::G, (; bcs, clock)::PatchLaws, face) where G = with_condition(bcs, face.index) do bc, i
    here = BoundaryFace(face.faces, face.index, face.cell, i)
    g(bc, respond(bc, here, clock.time), here)
end

# the value of φ in the cell across a face, that of the position moved back across a connection
@inline beyond(φ, face) = φ[face.N]
@inline beyond(x::Centre, face) = x.cells[face.N]
@inline beyond(x::Centre, face::ConnectionFace) = x.cells[face.P] + face.dPN
@inline beyond(p::Formula, face) = p.f(_beyond(p.fields, face)...)
@inline _beyond(φs::Tuple, face) = (beyond(first(φs), face), _beyond(Base.tail(φs), face)...)
@inline _beyond(::Tuple{}, face) = ()

# across a face from its cell P to N; `boundary_jump` to the boundary value of a face of cell P
@inline jump(J::FaceJump, face) = beyond(J.field, face) - J.field[face.P]
@inline boundary_jump(J::FaceJump, fID, P) = J.boundary[fID] - J.field[P]
# the jump with what it would work out for both cells of a face stored once
evaluated(J) = J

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
_unfitted_faces(bcs, mesh) = () # face values, given everywhere
_unfitted_faces(bcs::Tuple, mesh) = Tuple(patch_faces(bc) for bc ∈ bcs if out_of_plane(bc) || leaves_value(bc))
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
@inline jump_flux(face::BoundaryFace, J::FaceJump, gDiff) = _law_flux(face, J, J.field[face.cell], gDiff)
@inline jump_flux(face::BoundaryFace, J::CorrectedJump, gDiff) = corrected_flux(face, J.jump, J.grad[face.cell], gDiff)
@inline corrected_flux(face, J::FaceJump, ∇φP, gDiff) = _law_flux(face, J, at_foot(J.field[face.cell], ∇φP, face), gDiff)
# by the law of its condition from the value φP at the foot of the normal: a given gradient is itself
@inline _law_flux(face, J, φP, gDiff) = something(at_law((bc, r, here) -> _times_area(normal_gradient(bc, r, φP, here), face.area), J.laws, face),
    gDiff[face.index]*(J.boundary[face.index] - φP))
@inline _times_area(::Nothing, A) = nothing
@inline _times_area(g, A) = g*A
@inline jump_flux(face, J::CorrectedJump, gDiff) = (flux = jump_flux(face, J.jump, gDiff); flux + nonorthogonal_flux(face, J.grad, one(flux)))

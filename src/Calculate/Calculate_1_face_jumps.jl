export FaceJump, ShiftJump, corrected, balanced_by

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
or a `FaceView` the boundary values are those it holds, computed again before they are read. Jumps combine linearly
with face coefficients and numbers, `FaceJump(∇p) + gh_f*FaceJump(ρ, ρ_f)`. A least-squares `Grad` of
a jump, `Grad(J; region, scheme=LeastSquares(), bcs)`, fits its cell gradient (the
gradient of `φ` is that of `FaceJump(φ, φb)`); with `bcs` the conditions of the unknown it balances, its
empty patches carry no jump. [`NormalGradient`](@ref) gives its face flux.
"""
struct FaceJump{F,B,G} <: AbstractJump
    field::F
    boundary::B
    source::G
end
FaceJump(φ, φb) = FaceJump(φ, φb, nothing)
FaceJump(∇φ::Grad) = FaceJump(∇φ.field, ∇φ.buffer, ∇φ)
Adapt.adapt_structure(to, J::FaceJump) = FaceJump(adapt(to, J.field), adapt(to, J.boundary), nothing)

"""
    ShiftJump(φ, v)

What the jump of `φ v⋅x` across a connection lacks because the position `x` is not periodic: `φ_N v⋅s`, `s` the shift
of the cell across, and zero on every other face. With `p = p_rgh + ρ g⋅x` periodic, `ShiftJump(ρ, g)` lets gravity act
along the shift.
"""
struct ShiftJump{F,V} <: AbstractJump
    field::F
    vector::V
end
Adapt.@adapt_structure ShiftJump

"""
    balanced_by(J, p; region)

The jump `J` of what drives a flow beside its pressure `p`, whose boundary faces carry it only where the condition of `p` gives a value.
On the others (a wall) no flow answers to it: the pressure there balances it.
"""
balanced_by(J, p; region) = BalancedJump(J, unconnected(region_boundaries(region)[registered_name(region, p)]), region_mesh(region).faces, region.clock)
struct BalancedJump{J,B,F,C} <: AbstractJump
    jump::J
    bcs::B
    faces::F
    clock::C
end
Adapt.@adapt_structure BalancedJump
@inline function boundary_jump(J::BalancedJump, fID, P)
    Δ = boundary_jump(J.jump, fID, P)
    given = with_condition((bc, i) -> boundary_law(bc, BoundaryFace(J.faces, fID, P, i), patch_data(bc), (; J.clock.time)) isa Value, J.bcs, fID)
    ifelse(something(given, false), Δ, zero(Δ))
end
@inline jump(J::BalancedJump, face) = jump(J.jump, face)
refresh!(J::BalancedJump) = refresh!(J.jump)
read_ghosts!(mesh, J::BalancedJump) = read_ghosts!(mesh, J.jump)
_unscaled(J::BalancedJump) = _unscaled(J.jump)

struct ScaledJump{C,J,T} <: AbstractJump
    coefficient::C
    jump::J
    factor::T
end
Adapt.@adapt_structure ScaledJump

struct JumpSum{J<:Tuple} <: AbstractJump
    jumps::J
end
Adapt.@adapt_structure JumpSum

Base.:*(c, J::AbstractJump) = ScaledJump(c, J, true)
Base.:*(a::Number, J::AbstractJump) = ScaledJump(nothing, J, a)
Base.:*(a::Number, J::ScaledJump) = ScaledJump(J.coefficient, J.jump, a*J.factor)
function Base.:+(a::AbstractJump, b::AbstractJump)
    Js = (_terms(a)..., _terms(b)...)
    # the boundary values of each gradient are read after all are refreshed: two gradients cannot share one face buffer
    g = [J for J ∈ map(_unscaled, Js) if J isa FaceJump && !isnothing(J.source)]
    any(((i, J),) -> any(K -> K.boundary === J.boundary && K.source !== J.source, g[1:i-1]), enumerate(g)) &&
        throw(ArgumentError("the gradients of a jump sum share a face buffer: give each its own, `Grad(φ; buffer=...)`"))
    JumpSum(Js)
end
_unscaled(J::ScaledJump) = _unscaled(J.jump)
_unscaled(J) = J
_terms(J::JumpSum) = J.jumps
_terms(J::AbstractJump) = (J,)

# the value of φ in the cell across a face, that of the position moved back across a connection
@inline beyond(φ, face) = φ[face.N]
@inline beyond(x::Centre, face) = x.cells[face.N]
@inline beyond(x::Centre, face::ConnectionFace) = x.cells[face.P] + face.dPN
@inline beyond(p::Pointwise, face) = p.f(_beyond(p.fields, face)...)
@inline _beyond(φs::Tuple, face) = (beyond(first(φs), face), _beyond(Base.tail(φs), face)...)
@inline _beyond(::Tuple{}, face) = ()

# across a face from its cell P to N; `boundary_jump` to the boundary value of a face of cell P
@inline jump(J::FaceJump, face) = beyond(J.field, face) - J.field[face.P]
@inline jump(J::ScaledJump, face) = _scale(J, face.id, jump(J.jump, face))
@inline jump(J::JumpSum, face) = _sum(jump, J.jumps, face)
@inline jump(J::ShiftJump, face) = zero(J.field[face.P])
@inline jump(J::ShiftJump, face::ConnectionFace) = (φ = J.field[face.N]; φ*(oftype(face.shift, J.vector)⋅face.shift))
@inline boundary_jump(J::FaceJump, fID, P) = J.boundary[fID] - J.field[P]
@inline boundary_jump(J::ScaledJump, fID, P) = _scale(J, fID, boundary_jump(J.jump, fID, P))
@inline boundary_jump(J::JumpSum, fID, P) = _sum(boundary_jump, J.jumps, fID, P)
@inline boundary_jump(J::ShiftJump, fID, P) = zero(J.field[P])
# in the precision of the field: a Float64 factor (σ, Δρ) must not promote a Float32 jump
@inline _scale(J::ScaledJump, fID, v) = oftype(v, J.factor*_coefficient(J.coefficient, fID))*v

@inline _coefficient(::Nothing, fID) = true
@inline _coefficient(c, fID) = c[fID]
@inline _sum(f, Js::Tuple{Any}, args...) = f(first(Js), args...)
@inline _sum(f, Js::Tuple, args...) = _sum(f, Base.front(Js), args...) + f(last(Js), args...)

# boundary values read from a gradient's face buffer are refreshed with that gradient
refresh!(J::FaceJump) = (isnothing(J.source) || refresh!(J.source); nothing)
refresh!(::ShiftJump) = nothing
refresh!(J::ScaledJump) = refresh!(J.jump)
refresh!(J::JumpSum) = foreach(refresh!, J.jumps)

read_ghosts!(mesh, J::FaceJump) = read_ghosts!(mesh, J.field)
read_ghosts!(mesh, ::ShiftJump) = nothing # a rank owns both cells of its pairs
read_ghosts!(mesh, J::ScaledJump) = read_ghosts!(mesh, J.jump)
read_ghosts!(mesh, J::JumpSum) = foreach(j -> read_ghosts!(mesh, j), J.jumps)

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
read_ghosts!(mesh, J::CorrectedJump) = read_ghosts!(mesh, J.jump)

# A_f ∂J/∂n on a face, over n⋅d as a Laplacian's implicit part, to the boundary value on a boundary face (`NormalGradient`)
@inline jump_flux(face, J, gDiff) = conductance(face, gDiff)*jump(J, face)
@inline jump_flux(face::BoundaryFace, J, gDiff) = gDiff[face.index]*boundary_jump(J, face.index, face.cell)
@inline jump_flux(face::BoundaryFace, J::CorrectedJump, gDiff) = jump_flux(face, J.jump, gDiff) # the correction stops at the boundary
@inline jump_flux(face, J::CorrectedJump, gDiff) = (flux = jump_flux(face, J.jump, gDiff); flux + nonorthogonal_flux(face, J.grad, one(flux)))

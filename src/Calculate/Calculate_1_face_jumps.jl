export FaceJump, ShiftJump, corrected, jump_flux

abstract type AbstractJump end

"""
    FaceJump(φ, φb)
    FaceJump(∇φ::Grad)

The jump of the cell field `φ` across each face: `φ_N - φ_P` between two cells (a connection takes the
cell across), `φb_f - φ_P` on a boundary face, `φb` holding the boundary face values. From a `Grad`
the boundary values are its face buffer, refreshed by computing the gradient. Jumps combine linearly
with face coefficients and numbers, `FaceJump(∇p) + gh_f*FaceJump(ρ, ρ_f)`. A least-squares `Grad` of
a jump, `Grad(J; region, scheme=LeastSquares(), bcs)`, fits its cell gradient (the
gradient of `φ` is that of `FaceJump(φ, φb)`); with `bcs` the conditions of the unknown it balances, its
empty patches carry no jump. [`jump_flux`](@ref) gives its face flux.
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
of the pair, and zero on every other face. With `p = p_rgh + ρ g⋅x` periodic, `ShiftJump(ρ, g)` lets gravity act
along the shift.
"""
struct ShiftJump{F,V} <: AbstractJump
    field::F
    vector::V
end
Adapt.@adapt_structure ShiftJump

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

# across a face from its cell P to N; `boundary_jump` to the boundary value of a face of cell P
@inline jump(J::FaceJump, face) = J.field[face.N] - J.field[face.P]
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
    (refresh!(J); _least_squares!(grad, J, _empty_faces(BCs)))
_empty_faces(BCs) = Tuple(patch_faces(bc) for bc ∈ BCs if bc isa Empty)

"""
    corrected(∇J::Grad)

The jump of `∇J` (its field's `FaceJump`, or the jump it fits) with its non-orthogonal correction: its [`jump_flux`](@ref) adds
`A_f k_f⋅(∇J)_f` on faces between two cells, as a `Corrected()` Laplacian does.
"""
corrected(∇J::Grad) = CorrectedJump(_jump_of(∇J.field, ∇J), ∇J, ∇J.mesh.cells)
_jump_of(J::AbstractJump, ∇J) = J
_jump_of(φ, ∇φ) = FaceJump(∇φ)
struct CorrectedJump{J,G,C}
    jump::J
    grad::G
    cells::C
end
Adapt.@adapt_structure CorrectedJump
read_ghosts!(mesh, J::CorrectedJump) = read_ghosts!(mesh, J.jump)

"""
    jump_flux(face, J)

`A_f ∂J/∂n` of the face jump `J` at a `face` of `face_term!`: over `n⋅d` as a Laplacian's implicit part (a connection
taking its pair's cells and distance), zero on a boundary face. A [`corrected`](@ref) jump adds its non-orthogonal
correction on interior faces.
"""
@inline jump_flux(face, J) = joins_cells(face) ?
    orthogonal_coefficient(face.normal, face.e, face.area, face.delta)*jump(J, face) : zero(face.area)
@inline jump_flux(face, J::CorrectedJump) = _corrected(face, J, jump_flux(face, J.jump))
@inline _corrected(face::OrientedFace, J, flux) =
    joins_cells(face) ? flux + nonorthogonal_flux(getfield(face, :faces)[face.id], J.cells, J.grad, one(flux)) : flux
@inline _corrected(face::ConnectionFace, J, flux) = flux

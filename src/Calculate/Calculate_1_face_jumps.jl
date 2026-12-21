export FaceJump, corrected, jump_flux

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

@inline jump(J::FaceJump, fID, P, N) = J.field[N] - J.field[P]
@inline jump(J::ScaledJump, fID, P, N) = _scale(J, fID, jump(J.jump, fID, P, N))
@inline jump(J::JumpSum, fID, P, N) = _sum(jump, J.jumps, fID, P, N)
@inline jump(J::FaceJump, fID, P) = J.boundary[fID] - J.field[P]
@inline jump(J::ScaledJump, fID, P) = _scale(J, fID, jump(J.jump, fID, P))
# in the precision of the field: a Float64 factor (σ, Δρ) must not promote a Float32 jump
@inline _scale(J::ScaledJump, fID, v) = oftype(v, J.factor*_coefficient(J.coefficient, fID))*v
@inline jump(J::JumpSum, fID, P) = _sum(jump, J.jumps, fID, P)

@inline _coefficient(::Nothing, fID) = true
@inline _coefficient(c, fID) = c[fID]
@inline _sum(f, Js::Tuple{Any}, args...) = f(first(Js), args...)
@inline _sum(f, Js::Tuple, args...) = _sum(f, Base.front(Js), args...) + f(last(Js), args...)

# boundary values read from a gradient's face buffer are refreshed with that gradient
refresh!(J::FaceJump) = (isnothing(J.source) || grad!(J.source); nothing)
refresh!(J::ScaledJump) = refresh!(J.jump)
refresh!(J::JumpSum) = foreach(refresh!, J.jumps)

read_ghosts!(mesh, J::FaceJump) = read_ghosts!(mesh, J.field)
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
    jump_flux(fID, c1, c2, delta, faces, J)

`A_f ∂J/∂n` of the face jump `J` at a face of `face_term!` (owner `c1`, cell across `c2`, distance `delta`):
over `n⋅d` as a Laplacian's implicit part, a connection taking its pair distance, zero on a boundary face.
A [`corrected`](@ref) jump adds its non-orthogonal correction on interior faces.
"""
@inline jump_flux(fID, c1, c2, delta, faces, J) = c1 == c2 ? zero(eltype(faces.area)) :
    orthogonal_coefficient(faces.normal[fID], faces.e[fID], faces.area[fID], delta)*jump(J, fID, c1, c2)
@inline function jump_flux(fID, c1, c2, delta, faces, J::CorrectedJump)
    flux = jump_flux(fID, c1, c2, delta, faces, J.jump)
    c1 != c2 && faces.ownerCells[fID][2] == c2 || return flux
    flux + nonorthogonal_flux(faces[fID], J.cells, J.grad, one(flux))
end

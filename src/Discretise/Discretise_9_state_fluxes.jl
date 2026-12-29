export StateFlux, state_flux, state_jacobian, conditions, face_states

# NEW SECTION: fluxes of a state, several fields advanced as one unknown

"""
    StateFlux

The flux `F(W)` of a conservation law of several fields, `∂W/∂t + ∇⋅F(W) = S`, whose term is `Divergence(F, W; scheme)`, `W` a
`StateField`. A flux of your own is a type that holds the fields it reads, with `Adapt.@adapt_structure MyFlux`, and the methods

- `state_flux(F, face, scheme)` between the cells `face.P` and `face.N`, `scheme` the convection scheme of the term:
  `face_states(scheme, φ, ∇φ, face)` are the values of `φ` it gives either side of the face;
- `state_flux(F, face, c, laws)` at a boundary face of the cell `face.cell`, with the conditions `c` of its patch by field name
  and their laws (`face_value(c.U, laws.U, U, face)` is the value of `U` they give);
- `conditions(F)`, the names of the fields whose conditions it reads, `(:h, :U)`.

Both fluxes are one per field of the state, positive along the normal; `riemann_flux` gives that between two states of a law. A state
solved implicitly also needs their derivatives, `state_jacobian`.
"""
abstract type StateFlux end
# the gradient by which the flux takes the condition of `φ` at the foot of the normal, `nothing` where it reads none
foot_gradient(F::StateFlux, φ) = nothing

"""
    state_flux(F, face, scheme)
    state_flux(F, face, conditions, laws)

The flux of a state through `face`, one per field; see `StateFlux`.
"""
function state_flux end

"""
    state_jacobian(F, face) -> (∂F/∂W_P, ∂F/∂W_N)
    state_jacobian(F, face, conditions, laws) -> ∂F/∂W_P

The derivatives of `state_flux` with respect to the state of the cells of `face`, an `SMatrix` with a row and a column per
component of the state. An implicit state is solved with them (`solve!`): they set how fast its passes converge, not
where to, so a first-order or simplified flux may stand for the exact one.
"""
function state_jacobian end

"""
    conditions(F)

The names of the fields whose boundary conditions the `StateFlux` `F` reads.
"""
function conditions end
contract(::Type{<:StateFlux}) = (required=(state_flux, conditions), optional=(state_jacobian,))
has_jacobian(F) = !isempty(methods(state_jacobian, Tuple{typeof(F),Vararg}))

# the flux of a term through a face between two cells, and through a boundary face by the conditions `c` of its patch
@inline face_flux(t::Operator{<:StateFlux,<:Any,<:Any,<:Divergence}, face, gDiff) = scaled(t.sign, state_flux(t.flux, face, t.type.scheme))
@inline patch_flux(t::Operator{<:StateFlux}, c, face, step) = scaled(t.sign, state_flux(t.flux, face, c, patch_laws(c, face, step)))
@inline patch_laws(c, face, step) = map(bc -> (@inline; respond(bc, face, step.time)), c)

# the values of a scheme either side of a face, for a flux out of its owner and into it, from those `c` of its two cells
@inline face_states(s, φ, ∇φ, face) = face_states(s, CellPair(φ, ∇φ, face.P, face.N), face)
@inline face_states(s, c, face) = (out = one(face.area); (face_value(s, face, out, c), face_value(s, face, -out, c)))
# the value a condition and its law give at boundary face `face` beside the cell value φP
@inline face_value(bc, law, φ::AbstractField, face) = patch_value(bc, law, φ[face.cell], face)
@inline patch_value(bc, law, φP, face) = convert(typeof(φP), face_value(bc, law, φP, face))

# ∇φ·n of a face between two cells: their difference along e, the rest of n from the mean gradient ∇φf
@inline function normal_gradient(φ::AbstractField, ∇φf, face)
    (; e, normal) = face
    en = e ⋅ normal
    (φ[face.N] - φ[face.P])/face.delta*en + reconstruct(∇φf, normal - en*e)
end
@inline mean_value(φ, face) = (φ[face.P] + φ[face.N])/2

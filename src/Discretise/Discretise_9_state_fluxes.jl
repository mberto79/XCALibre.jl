export StateFlux, state_flux, state_jacobian

# NEW SECTION: fluxes of a state, several fields advanced as one unknown

"""
    StateFlux

A flux of the fields of a `StateField` together. A flux of your own is a type with two methods, each returning one flux per
field of the state, positive along the normal:

- `state_flux(::MyFlux, flux, data, face)` between the cells `face.P` and `face.N`;
- `state_flux(::MyFlux, flux, data, face, c, laws)` at a boundary face of the cell `face.cell`, with the conditions `c` of
  its patch by field name and their laws (`face_value(c.U, laws.U, U, face)` is the value of `U` they give).

A state solved implicitly also needs their derivatives, `state_jacobian`.

Its term in an equation is `Operator(flux, W, 1, MyFlux(), data)`: `flux` a face field or `nothing`, `data` a named tuple of
what it reads.
"""
abstract type StateFlux end

"""
    state_flux(::StateFlux, flux, data, face[, conditions, laws])

The flux of a state through `face`, one per field; see `StateFlux`.
"""
function state_flux end

"""
    state_jacobian(::StateFlux, flux, data, face) -> (∂F/∂W_P, ∂F/∂W_N)
    state_jacobian(::StateFlux, flux, data, face, conditions, laws) -> ∂F/∂W_P

The derivatives of `state_flux` with respect to the state of the cells of `face`, an `SMatrix` with a row and a column per
component of the state. An implicit state is solved with them (`solve!`): they set how fast its passes converge, not
where to, so a first-order or simplified flux may stand for the exact one.
"""
function state_jacobian end
contract(::Type{<:StateFlux}) = (required=(state_flux,), optional=(state_jacobian,))
has_jacobian(s) = !isempty(methods(state_jacobian, Tuple{typeof(s),Vararg}))

# the flux of a term through a face between two cells, and through a boundary face by the conditions `c` of its patch
@inline face_flux(t::Operator{<:Any,<:Any,<:Any,<:StateFlux}, face, gDiff) = scaled(t.sign, state_flux(t.type, t.flux, t.grad, face))
@inline function patch_flux(t::Operator{<:Any,<:Any,<:Any,<:StateFlux}, c, face, step)
    scaled(t.sign, state_flux(t.type, t.flux, t.grad, face, c, patch_laws(c, face, step)))
end
@inline patch_laws(c, face, step) = map(bc -> (@inline; boundary_law(bc, face, patch_data(bc), (; step.time))), c)

# the values of a scheme either side of a face: for a flux out of its owner, and into it
@inline function face_states(s, φ, ∇φ, face)
    c, out = CellPair(φ, ∇φ, face.P, face.N), one(face.area)
    face_value(s, face, out, c), face_value(s, face, -out, c)
end
# the value a condition and its law give at boundary face `face`
@inline face_value(bc, law, φ::AbstractField, face) = (φP = φ[face.cell]; convert(typeof(φP), face_value(bc, law, φP, face)))

# ∇φ·n of a face between two cells: their difference along e, the rest of n from the mean gradient ∇φf
@inline function normal_gradient(φ::AbstractField, ∇φf, face)
    (; e, normal) = face
    en = e ⋅ normal
    (φ[face.N] - φ[face.P])/face.delta*en + reconstruct(∇φf, normal - en*e)
end
@inline mean_value(φ, face) = (φ[face.P] + φ[face.N])/2

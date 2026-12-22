export StateFlux, state_flux

# NEW SECTION: fluxes of a state, several fields advanced as one unknown

"""
    StateFlux

A flux of the fields of a `StateField` together. A flux of your own is a type with two methods, each returning one flux per
field of the state, positive along the normal:

- `state_flux(::MyFlux, flux, data, face)` between the cells `face.P` and `face.N`;
- `state_flux(::MyFlux, flux, data, face, c, laws)` at a boundary face of the cell `face.cell`, with the conditions `c` of
  its patch by field name and their laws (`face_value(c.U, laws.U, U, face)` is the value of `U` they give).

Its term in an equation is `Operator(flux, W, 1, MyFlux(), data)`: `flux` a face field or `nothing`, `data` a named tuple of
what it reads.
"""
abstract type StateFlux end

"""
    state_flux(::StateFlux, flux, data, face[, conditions, laws])

The flux of a state through `face`, one per field; see `StateFlux`.
"""
function state_flux end
contract(::Type{<:StateFlux}) = (required=(state_flux,), optional=())

# the flux of a term through a face between two cells, and through a boundary face by the conditions `c` of its patch
@inline face_flux(t::Operator{<:Any,<:Any,<:Any,<:StateFlux}, face, gDiff) = scaled(t.sign, state_flux(t.type, t.flux, t.grad, face))
@inline function patch_flux(t::Operator{<:Any,<:Any,<:Any,<:StateFlux}, c, face, step)
    laws = map(bc -> (@inline; boundary_law(bc, face, patch_data(bc), (; step.time))), c)
    scaled(t.sign, state_flux(t.type, t.flux, t.grad, face, c, laws))
end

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

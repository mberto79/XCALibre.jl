# NEW SECTION: matrix rows of the face pairs of `mesh.connections`

# one side of a face pair: `face` the pair seen from its owning face (`face.P` its cell, `face.N` the cell across),
# `partner` the partner face, `owning` true on the owning side. Both sides take the coefficients of the owning face
struct PairSide{CF,I,B}
    face::CF
    partner::I
    owning::B
end

# |E_f| and the cell distance Δ of a face pair
@inline function connection_distance(faces, cells, fID, cID, pcID, transform)
    Sf = faces.area[fID]*faces.normal[fID]
    e = faces.e[fID]
    Ef = ((Sf⋅Sf)/(Sf⋅e))*e
    norm(Ef), norm((cells.centre[pcID] - transform.distance) - cells.centre[cID])
end

# the pair of boundary face fID, seen from its side
@inline function pair_side(c, faces, cells, boundary_cellsID, fID)
    k = c.pair[fID]
    kk = abs(k)
    f, p = c.face[kk], c.partner[kk]
    PairSide(ConnectionFace(faces, cells, f, boundary_cellsID[f], boundary_cellsID[p], c.transform[kk]), p, k > 0)
end
@inline is_paired(pair, fID) = fID <= length(pair) && !iszero(pair[fID])

# this side's face takes the linear value of the interior face the pair stands for
@inline pair_value!(phif, phi, s) =
    (phif[_own_face(s)] = face_value(Linear(), s.face, nothing, CellPair(phi, nothing, s.face.P, s.face.N)); nothing)

# this side's face and cell, and the cell across
@inline _own_face(s) = s.owning ? s.face.id : s.partner
@inline _other_face(s) = s.owning ? s.partner : s.face.id
@inline own_cell(s) = s.owning ? s.face.P : s.face.N
@inline other_cell(s) = s.owning ? s.face.N : s.face.P
@inline _distances(s) = (f = s.face; connection_distance(getfield(f, :faces), getfield(f, :cells), f.id, f.P, f.N,
    getfield(f, :transform)))

# the terms of face fID of a boundary cell on a pair: the off-diagonal entry written here, the diagonal and source
# returned to the row
@inline function pair_rows!(terms, s, w)
    z = zero(eltype(w.nzval))
    _sum_pair_terms(z, z, terms, s, w)
end
@inline _sum_pair_terms(AP, BP, ::Tuple{}, s, w) = (AP, BP)
@inline function _sum_pair_terms(AP, BP, terms::Tuple, s, w)
    ap, bp = pair_terms(first(terms), s, w)
    _sum_pair_terms(AP + oftype(AP, ap), BP + oftype(BP, bp), Base.tail(terms), s, w)
end

# Row P gets A[P,P] += ac, A[P,C] += an; row C gets A[C,C] += -an, A[C,P] += -ac (one writer per entry).
# Returns this side's diagonal (b gets nothing).
@inline function _pair_row!(s, w, ac, an)
    (; nzval, rowptr, colval, cellID) = w
    if s.owning
        nzval[spindex(rowptr, colval, cellID, s.face.N)] += an
        return ac, zero(ac)
    else
        nzval[spindex(rowptr, colval, cellID, s.face.P)] += -ac
        return -an, zero(an)
    end
end

@inline pair_terms(term::Operator{F,P,I,<:Union{Time,Si}}, s, w) where {F,P,I} = (z = zero(eltype(w.nzval)); (z, z))

@inline function pair_terms(term::Operator{F,P,I,Laplacian{Linear}}, s, w) where {F,P,I}
    Ef_mag, Δ = _distances(s)
    gamma = -term.sign*(term.flux[s.face.id]*Ef_mag)/Δ
    _pair_row!(s, w, gamma, -gamma)
end

# explicit fluxes at a pair: the transpose stress of the pair's interior face; no non-orthogonal correction
@inline function pair_terms(term::Operator{F,P,I,Laplacian{Linear},<:Tuple{Any,Vararg}}, s, w) where {F,P,I}
    ap, bp = pair_terms(Operator(term.flux, term.phi, term.sign, term.type), s, w)
    ap, _explicit_rhs(bp, _explicit_sum(term.grad, term, s, w.cells, w.faces), term.sign, w.component)
end

@inline explicit_flux(::NonOrthogonal, t, s::PairSide, cells, faces) = nothing

# Γ of the owning face, the product interpolated with face-distance weights: both faces take the same face tensor
@inline function explicit_flux(p::TransposeStress, t, s::PairSide, cells, faces)
    fID, pfID, cID, pcID = _own_face(s), _other_face(s), own_cell(s), other_cell(s)
    delta, pdelta = faces.delta[fID], faces.delta[pfID]
    w = pdelta/(delta + pdelta) # share of this side's cell
    μT = _stress_product(p.cell, t.flux, s.face.id, cID, pcID, w, dev2(p.grad[cID]'), dev2(p.grad[pcID]'))
    (μT*faces.normal[fID])*faces.area[fID]
end

# the gradients of the pair's two cells weighted as the transpose stress's, K of the owning face
@inline function explicit_flux(p::CrossDiffusion, t, s::PairSide, cells, faces)
    fID, pfID, cID, pcID = _own_face(s), _other_face(s), own_cell(s), other_cell(s)
    delta, pdelta = faces.delta[fID], faces.delta[pfID]
    w = pdelta/(delta + pdelta)
    cross_diffusion(p.K[s.face.id], faces.normal[fID], w*p.grad[cID] + (one(w) - w)*p.grad[pcID], faces.area[fID])
end

# the pair's flux of a Laplacian term into this side's cell, as its matrix row (its coefficient's rounding too) and
# explicit parts give it
@inline function face_flux(term::Operator{F,P,I,<:Laplacian}, s::PairSide, cells, faces) where {F,P,I}
    Ef_mag, Δ = _distances(s)
    cID = own_cell(s)
    _add_flux((term.flux[s.face.id]*Ef_mag)/Δ*(term.phi[other_cell(s)] - term.phi[cID]),
        _explicit_sum(term.grad, term, s, cells, faces))
end

# convection: schemes without pair coefficients of their own take those of Upwind, LUSTDC and LUSTLU those of LUST
@inline pair_terms(term::Operator{F,P,I,<:Divergence}, s, w) where {F,P,I} = _pair_divergence(term.type.scheme, term, s, w)
@inline _pair_divergence(::Union{Linear,Upwind,LUST}, term, s, w) = _pair_row!(s, w, pair_coefficients(term, s)...)
@inline _pair_divergence(::LUSTDC, term, s, w) = pair_terms(_lust(term), s, w)
@inline function _pair_divergence(::LUSTLU, term, s, w)
    ap, bp = pair_terms(_lust(term), s, w)
    ap, bp + _lustlu_source(term, term.grad, s, w.cells, w.faces, w.component)
end
@inline _pair_divergence(scheme, term, s, w) = pair_terms(_upwind(term), s, w)
# the diagonal term of a bounded scheme, -σ times this side's outward flux
@inline function _pair_divergence(b::Bounded, term, s, w)
    ap, bp = pair_terms(_with_scheme(term, b.scheme), s, w)
    F = term.sign*term.flux[s.face.id]
    ap - (s.owning ? F : -F), bp
end

# the convection coefficients (a_P, a_C) of the owning cell P and the cell across C at a pair, a_P φ_P + a_C φ_C its
# flux out of P: σF times the scheme's weights, upwind by the flux F itself, as on interior faces
@inline pair_coefficients(term, s) = _pair_coefficients(term.type.scheme, term.sign, term.flux[s.face.id],
    () -> face_weights(Linear(), s.face, nothing))
@inline _pair_coefficients(::Linear, σ, F, weights) = (mdot = σ*F; (w, wn) = weights(); (mdot*w, mdot*wn))
@inline _pair_coefficients(::Upwind, σ, F, weights) = (σ*max(F, zero(F)), -σ*max(-F, zero(F))) # flow leaves P, C
@inline function _pair_coefficients(::LUST, σ, F, weights)
    acLinear, anLinear = _pair_coefficients(Linear(), σ, F, weights)
    acUpwind, anUpwind = _pair_coefficients(Upwind(), σ, F, weights)
    TF = typeof(F)
    TF(0.75)*acLinear + TF(0.25)*acUpwind, TF(0.75)*anLinear + TF(0.25)*anUpwind
end

# the pair's flux of a term out of the owning cell, sign included, as its matrix rows give it
@inline pair_flux(term::Operator{F,P,I,<:Laplacian}, s, cells, faces) where {F,P,I} = term.sign*face_flux(term, s, cells, faces)
@inline function pair_flux(term::Operator{F,P,I,<:Divergence}, s, cells, faces) where {F,P,I}
    ac, an = pair_coefficients(term, s)
    ac*term.phi[s.face.P] + an*term.phi[s.face.N]
end

# the pair's flux out of the owning face, added to both faces of the pair by the owning face's work item
@inline function add_pair_flux!(flux, term, c, cells, faces, boundary_cellsID, f)
    s = pair_side(c, faces, cells, boundary_cellsID, f)
    s.owning || return nothing
    Δ = pair_flux(term, s, cells, faces)
    flux[f] += Δ
    flux[s.partner] -= Δ
    nothing
end

# LUSTLU: the explicit correction of the upwind quarter; both sides take the flux of the owning face, and each adds
# the correction to its own cell
@inline function _lustlu_source(term, grad, s, cells::AbstractVector{<:Cell{TF}}, faces, component) where TF
    fP, cP, fC, cC = s.face.id, s.face.P, s.partner, s.face.N
    flux = term.sign*term.flux[fP] # out of the owning cell
    fU, uID = term.flux[fP] > zero(flux) ? (fP, cP) : (fC, cC) # upwind by the flux itself, as on interior faces
    δ = _component(reconstruct(grad[uID], faces.centre[fU] - cells.centre[uID]), component)
    source = -flux*TF(0.25)*δ # into the owning cell
    s.owning ? source : -source
end
@inline _component(δ, ::Nothing) = δ
@inline _component(δ, component) = δ[component.value]

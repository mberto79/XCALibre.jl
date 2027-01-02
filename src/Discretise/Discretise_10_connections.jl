# NEW SECTION: matrix rows of the face pairs of `mesh.connections`

# one side of a face pair: `face` the pair seen from its owning face (`face.P` its cell, `face.N` the cell across),
# `owning` true on the owning side. Both sides take the coefficients of the owning face
struct PairSide{CF,B}
    face::CF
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
    PairSide(ConnectionFace(faces, cells, f, p, boundary_cellsID[f], boundary_cellsID[p], c.transform[kk]), k > 0)
end
@inline is_paired(pair, fID) = fID <= length(pair) && !iszero(pair[fID])

# this side's face takes the linear value of the interior face the pair stands for
@inline pair_value!(phif, phi, s) =
    (phif[_own_face(s)] = face_value(Linear(), s.face, nothing, CellPair(phi, nothing, s.face.P, s.face.N)); nothing)

# this side's face and cell, and the cell across
@inline _own_face(s) = s.owning ? s.face.id : s.face.partner
@inline _other_face(s) = s.owning ? s.face.partner : s.face.id
@inline own_cell(s) = s.owning ? s.face.P : s.face.N
@inline other_cell(s) = s.owning ? s.face.N : s.face.P
# the point x beside the cell across, moved to this side
@inline from_across(s, x) = (d = getfield(s.face, :transform).distance; s.owning ? x - d : x + d)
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

# Γ |S_f| ∂φ/∂n into this side's cell, in the operation order of its matrix row
@inline diffusive_flux(Γ, φ, s) = ((Ef_mag, Δ) = _distances(s); (Γ*Ef_mag)/Δ*(φ[other_cell(s)] - φ[own_cell(s)]))

# the weight of this side's cell from the face distances, for the explicit stress and cross diffusion
@inline _own_share(s, faces) = (δ = faces.delta[_own_face(s)]; δ′ = faces.delta[_other_face(s)]; δ′/(δ + δ′))

@inline explicit_flux(::NonOrthogonal, t, s::PairSide, cells, faces) = nothing

# Γ of the owning face, the product interpolated with face-distance weights: both faces take the same face tensor
@inline function explicit_flux(p::TransposeStress, t, s::PairSide, cells, faces)
    fID, cID, pcID, w = _own_face(s), own_cell(s), other_cell(s), _own_share(s, faces)
    μT = _stress_product(p.cell, t.flux, s.face.id, cID, pcID, w, dev2(p.grad[cID]'), dev2(p.grad[pcID]'))
    (μT*faces.normal[fID])*faces.area[fID]
end

# the gradients of the pair's two cells weighted as the transpose stress's, K of the owning face
@inline function explicit_flux(p::CrossDiffusion, t, s::PairSide, cells, faces)
    fID, w = _own_face(s), _own_share(s, faces)
    cross_diffusion(p.K[s.face.id], faces.normal[fID], w*p.grad[own_cell(s)] + (one(w) - w)*p.grad[other_cell(s)], faces.area[fID])
end

# the pair's flux of a Laplacian term into this side's cell, as its matrix row (its coefficient's rounding too) and
# explicit parts give it
@inline function face_flux(term::Operator{F,P,I,<:Laplacian}, s::PairSide, cells, faces) where {F,P,I}
    _add_flux(diffusive_flux(term.flux[s.face.id], term.phi, s), _explicit_sum(term.grad, term, s, cells, faces))
end

# the scheme of a pair's matrix rows: those with a correction, but LUSTLU, take LUST or Upwind as on boundary faces
@inline pair_scheme(s::Union{Linear,Upwind,LUST,LUSTLU}) = s
@inline pair_scheme(::LUSTDC) = LUST()
@inline pair_scheme(::ConvectionScheme) = Upwind()
@inline pair_scheme(b::Bounded) = Bounded(pair_scheme(b.scheme))
# the scheme whose face value the matrix balances at `face`
@inline matrix_scheme(s, face) = s
@inline matrix_scheme(s, ::ConnectionFace) = pair_scheme(s)

# the rows of an interior face: both sides take the flux out of the owning cell, a bounded scheme's diagonal and the
# correction their own share of it
@inline function pair_terms(term::Operator{F,P,I,<:Divergence}, s, w) where {F,P,I}
    scheme = pair_scheme(term.type.scheme)
    flux = term.flux[s.face.id]
    ϕ = term.sign*flux
    ap, bp = _pair_row!(s, w, pair_coefficients(term, s)...)
    out = s.owning ? ϕ : -ϕ
    ap - _bounded_part(term, s), has_correction(scheme) ? -out*_pair_correction(scheme, term, s, flux, w) : bp
end
@inline _pair_correction(scheme, term, s, flux, w) = pick(face_correction(scheme, s.face, flux,
    CellPair(term.phi, term.grad, s.face.P, s.face.N)), w.component)

# (a_P, a_C) of a pair, a_P φ_P + a_C φ_C its convective flux out of the owning cell P
@inline function pair_coefficients(term, s)
    flux = term.flux[s.face.id]
    wP, wN = face_weights(pair_scheme(term.type.scheme), s.face, flux)
    ϕ = term.sign*flux
    ϕ*wP, ϕ*wN
end

# a deferred term: this side's flux and the diagonal of a bounded scheme at the current values
@inline function pair_terms(term::Operator{F,P,I,<:Deferred}, s, w) where {F,P,I}
    t = unmarked(term)
    z, flux = zero(eltype(w.nzval)), face_flux(t, s.face, nothing)
    isnothing(flux) && return z, z
    out = s.owning ? flux : -flux
    z, pick(_bounded_part(t, s)*term.phi[own_cell(s)] - out, w.component)
end
# the diagonal coefficient a bounded scheme takes away on this side of the pair
@inline _bounded_part(t, s) = zero(eltype(getfield(s.face, :faces).area))
@inline _bounded_part(t::Operator{F,P,I,<:Divergence{<:Bounded}}, s) where {F,P,I} =
    (ϕ = t.sign*t.flux[s.face.id]; s.owning ? ϕ : -ϕ)

@inline face_flux(term::Operator{F,P,I,<:Laplacian}, face::ConnectionFace, gDiff) where {F,P,I} =
    term.sign*face_flux(term, PairSide(face, true), getfield(face, :cells), getfield(face, :faces))

# the pair's flux out of the owning face, added to both faces of the pair by the owning face's work item
@inline function add_pair_flux!(flux, term, c, cells, faces, boundary_cellsID, f)
    s = pair_side(c, faces, cells, boundary_cellsID, f)
    s.owning || return nothing
    Δ = face_flux(term, s.face, nothing)
    flux[f] += Δ
    flux[s.face.partner] -= Δ
    nothing
end

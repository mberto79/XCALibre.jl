# NEW SECTION: matrix rows of the face pairs of `mesh.connections`

# one side of a face pair: `face` the pair seen from its owning face (`face.P` its cell, `face.N` the cell across),
# `owning` true on the owning side. Both sides take the coefficients of the owning face
struct PairSide{CF,B}
    face::CF
    owning::B
end

# the pair of boundary face fID, seen from its side
@inline function pair_side(c, faces, cells, boundary_cellsID, fID)
    k = c.pair[fID]
    kk = abs(k)
    f, p = c.face[kk], c.partner[kk]
    PairSide(ConnectionFace(faces, cells, f, p, boundary_cellsID[f], boundary_cellsID[p], c.transform[kk]), k > 0)
end
# the pair as if this side owned it
@inline function seen_from_here(s)
    f = s.face
    s.owning ? f : ConnectionFace(getfield(f, :faces), getfield(f, :cells), getfield(f, :partner), getfield(f, :fID), getfield(f, :N), getfield(f, :P), inv(getfield(f, :transform)))
end
@inline is_paired(pair, fID) = fID <= length(pair) && !iszero(pair[fID])

# this side's face and cell, and the cell across, whose values it indexes in the axes of this side
@inline _transform(s) = getfield(s.face, :transform)
@inline _own_face(s) = s.owning ? getfield(s.face, :fID) : getfield(s.face, :partner)
@inline own_cell(s) = s.owning ? getfield(s.face, :P) : getfield(s.face, :N)
@inline other_cell(s) = (R = _transform(s).rotation; s.owning ? across(getfield(s.face, :N), R') : across(getfield(s.face, :P), R))
# a value in the axes of the owning side, in those of this side; the point x beside the cell across, moved to this side
@inline to_side(s, q) = s.owning ? q : rotate(_transform(s).rotation, q)
@inline from_across(s, x) = s.owning ? to_owner(_transform(s), x) : to_partner(_transform(s), x)

# this side's face takes the linear value of the interior face the pair stands for
@inline pair_value!(phif, phi, s) =
    (phif[_own_face(s)] = to_side(s, face_value(Linear(), s.face, nothing, CellPair(phi, nothing, s.face.P, s.face.N))); nothing)

# the terms of face fID of a boundary cell on a pair, the rows of an interior face: a_P φ_P + a_N φ_N - b out of the owning
# cell, the same with the opposite sign into the other. Returns this side's diagonal and source; its entry in the column of
# the cell across is written here (one writer per entry)
@inline function pair_row!(terms, s, gDiff, w)
    (; component) = w
    φ, z = first(terms).phi, _zero_of(component, eltype(w.nzval))
    aP, aN, b = _face_coeffs(map(_conservative, terms), z, s.face, s.face.P, s.face.N, gDiff)
    own, other = s.owning ? (aP, aN) : (-aN, -aP)
    a0, b0 = fold_terms(_with_own_part, (zero(aP), z), terms, s)
    own - a0, pick(b0 + (s.owning ? b : -to_side(s, b)), component) + _off_diagonal!(w, s, other_cell(s), other, φ)
end
@inline _zero_of(::Nothing, ::Type{F}) where F = zero(F)
@inline _zero_of(component, ::Type{F}) where F = zero(SVector{3,F})

# the terms without what a bounded scheme takes off the diagonal, each side's own share: a_0 φ_P, at the current values of a deferred term
@inline _conservative(t::Operator) = Operator(t.flux, t.phi, t.sign, _conservative(t.type), t.grad)
@inline _conservative(k) = k
@inline _conservative(k::Deferred) = Deferred(_conservative(k.kind))
@inline _conservative(k::Divergence{<:Bounded}) = Divergence(k.scheme.scheme)
@inline _with_own_part((a, b), t, s) = (a + _bounded_part(t, s), b)
@inline _with_own_part((a, b), t::Operator{<:Any,<:Any,<:Any,<:Deferred}, s) = (a, b + _bounded_part(unmarked(t), s)*t.phi[own_cell(s)])

# the diagonal coefficient a bounded scheme takes away on this side of the pair
@inline _bounded_part(t, s) = zero(eltype(getfield(s.face, :faces).area))
@inline _bounded_part(t::Operator{F,P,I,<:Divergence{<:Bounded}}, s) where {F,P,I} =
    (ϕ = t.sign*t.flux[s.face.id]; s.owning ? ϕ : -ϕ)
@inline _bounded_part(t, face::BoundaryFace) = zero(eltype(getfield(face, :faces).area))
@inline _bounded_part(t::Operator{F,P,I,<:Divergence{<:Bounded}}, face::BoundaryFace) where {F,P,I} = t.sign*t.flux[face.index]

# NEW SECTION: vectors across a connection that turns

# a_N φ_N of a vector beyond a turn mixes its components, R φ_N: the matrix, one for the three, takes the part
# a_N cos(θ) φ_N and each solve the rest from the present values. No larger part converges on every mesh
@inline implicit_share(R) = max((tr(R) - one(eltype(R)))/2, zero(eltype(R)))
@inline explicit_share(φ, j) = φ[j] - implicit_share(j.rotation)*φ[j.id]

# the entry a of this side's row for the cell j across; returns what it leaves to the right-hand side
@inline _off_diagonal!(w, s, j, a, φ) = (_add_entry!(w, local_index(j), a); zero(a))
@inline _off_diagonal!(w, s, j::Across, a, φ) = _turned_entry!(w.component, w, s, j, a, φ)
@inline _turned_entry!(::Nothing, w, s, j, a, φ) = (_add_entry!(w, j.id, a); zero(a))
@inline function _turned_entry!(component, w, s, j, a, φ)
    _add_entry!(w, j.id, a*implicit_share(j.rotation))
    f, rest = _own_face(s), -a*pick(explicit_share(φ, j), component)
    w.turned.coefficient[f] = a
    w.turned.rest[component.value][f] = rest
end
@inline _add_entry!((; nzval, rowptr, colval, cellID), j, a) = (nzval[spindex(rowptr, colval, cellID, j)] += a; nothing)

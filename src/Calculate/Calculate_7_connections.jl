# Face pairs that join two patches (periodic patches today, their pairs from the BC through `connection`):
# each pair is an interior face across the seam. Stage 12 moves the pairs to the mesh and this loop into the operators.

# NEW SECTION: connection loop

# pair(fID, pfID, cID, pcID, transform, faces, cells, φ, args...) once per face pair on the mesh of field φ: face
# fID of cell cID on the patch that owns the pairs, its partner face pfID of cell pcID across
function connection_loop!(pair, BCs, φ, args...)
    (; faces, cells) = φ.mesh
    map(BC -> _connection_launch!(connection(BC), pair, faces, cells, φ, args), BCs)
    nothing
end

_connection_launch!(::Nothing, pair, faces, cells, φ, args) = nothing
_connection_launch!((IDs_range, face_map, transform), pair, faces, cells, φ, args) = launch!(
    _connection_loop!, length(IDs_range), pair, faces, cells, IDs_range, face_map, transform, (φ, args...))

@kernel inbounds=true function _connection_loop!(pair, faces, cells, IDs_range, face_map, transform, args)
    i = @index(Global)
    fID = IDs_range[i]
    pfID = face_map[i]
    pair(fID, pfID, faces.ownerCells[fID][1], faces.ownerCells[pfID][1], transform, faces, cells, args...)
end

# NEW SECTION: face values on interior faces and connections

# linear; other boundary faces keep the cell value
interpolate_connected!(phif, phi, BCs) =
    (interpolate!(phif, phi); connection_loop!(_linear_pair!, BCs, phif, phi))

# van Leer; other boundary faces keep the cell value
interpolate_vanleer_connected!(phif, phi, grad, mdotf, BCs) =
    (interpolate_vanleer!(phif, phi, grad, mdotf, launch_config(phif));
    connection_loop!(_vanleer_pair!, BCs, phif, phi, grad, mdotf))

# upwind with the boundary values of `BCs` at `time`; a connection takes the cell its flux leaves
function interpolate_upwind!(phif, phi, mdotf, BCs, time)
    interpolate_upwind!(phif, phi, mdotf, launch_config(phif))
    correct_boundaries!(phif, phi, BCs, time, launch_config(phif))
    connection_loop!(_upwind_pair!, BCs, phif, phi, mdotf)
end

# van Leer with the boundary values of `BCs` at `time`
function interpolate_vanleer!(phif, phi, grad, mdotf, BCs, time)
    interpolate_vanleer!(phif, phi, grad, mdotf, launch_config(phif))
    correct_boundaries!(phif, phi, BCs, time, launch_config(phif))
    connection_loop!(_vanleer_pair!, BCs, phif, phi, grad, mdotf)
end

# zero on boundary faces; a connection is an interior face
function zero_boundary_faces!(phif, BCs)
    for BC ∈ BCs
        is_connection(BC) || _zero_faces!(phif, BC.IDs_range)
    end
end
_zero_faces!(phif::FaceScalarField, r) = fill!(view(phif.values, r), 0)
_zero_faces!(psif::FaceVectorField, r) = foreach(c -> _zero_faces!(c, r), (psif.x, psif.y, psif.z))

# weights from the face distances of the pair
@inline function _linear_pair!(fID, pfID, cID, pcID, transform, faces, cells, phif, phi)
    w = faces.delta[pfID]/(faces.delta[fID] + faces.delta[pfID])
    one_w = one(w) - w
    v = w*phi[cID] + one_w*phi[pcID]
    phif[fID] = v
    phif[pfID] = v
end

@inline function _upwind_pair!(fID, pfID, cID, pcID, transform, faces, cells, phif, phi, mdotf)
    uID = mdotf[fID] >= zero(eltype(mdotf.values)) ? cID : pcID
    phif[fID] = phi[uID]
    phif[pfID] = phi[uID]
end

# projects the upwind gradient on the vector between the pair's cells, as an interior face does
@inline function _vanleer_pair!(fID, pfID, cID, pcID, transform, faces, cells, phif, phi, grad, mdotf)
    d = (cells.centre[pcID] - transform.distance) - cells.centre[cID]
    uID, dID, s = mdotf[fID] >= 0 ? (cID, pcID, 1) : (pcID, cID, -1)
    phi_U = phi[uID]
    v = _vanleer_value(phi_U, phi[dID] - phi_U, 2*s*_project(grad[uID], d))
    phif[fID] = v
    phif[pfID] = v
end

# NEW SECTION: face terms that difference the two cells of a face

# buf = term(fID, c1, c2, delta, faces, args...) per face (c1 = c2 on a boundary face); a connection takes the
# cell across and the pair's cell distance, its partner face `partner` of that value (`-` flux, `identity` value)
function face_term!(buf, term, BCs, args...; partner=-)
    faces = buf.mesh.faces
    launch!(_face_term!, length(faces), buf, term, faces, args)
    connection_loop!(_term_pair!, BCs, buf, term, partner, args)
end

@kernel inbounds=true function _face_term!(buf, term, faces, args)
    fID = @index(Global)
    c1, c2 = faces.ownerCells[fID]
    buf[fID] = term(fID, c1, c2, faces.delta[fID], faces, args...)
end

@inline function _term_pair!(fID, pfID, cID, pcID, transform, faces, cells, buf, term, partner, args)
    _, Δ = connection_distance(faces, cells, fID, cID, pcID, transform)
    v = term(fID, cID, pcID, Δ, faces, args...)
    buf[fID] = v
    buf[pfID] = partner(v)
end

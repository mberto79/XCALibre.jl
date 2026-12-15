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

# zero on boundary faces; a connection is an interior face
function zero_boundary_faces!(phif, BCs)
    for BC ∈ BCs
        is_connection(BC) || _zero_faces!(phif, BC.IDs_range)
    end
end
_zero_faces!(phif::FaceScalarField, r) = fill!(view(phif.values, r), 0)
_zero_faces!(psif::FaceVectorField, r) = foreach(c -> _zero_faces!(c, r), (psif.x, psif.y, psif.z))

# the shift of every connection in BCs must be perpendicular to `v`, else an ArgumentError naming `what`
function check_shift_perpendicular(BCs, v, what)
    for BC ∈ BCs
        c = connection(BC)
        isnothing(c) && continue
        s = c[3].distance
        abs(s⋅v) <= sqrt(eps(eltype(s)))*norm(s)*norm(v) || throw(ArgumentError(
            "the periodic patch pair shifted by $(Vector(s)) is not perpendicular to $what $(Vector(v)): " *
            "both faces of a pair take one value of $what, exact only across a shift perpendicular to it"))
    end
    nothing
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

# NEW SECTION: connection loop over face pairs joining two patches (periodic today); stage 12 moves the pairs to the mesh

# pair(fID, pfID, cID, pcID, transform, faces, cells, φ, args...) once per face pair on `mesh`: face
# fID of cell cID on the patch that owns the pairs, its partner face pfID of cell pcID across
function connection_loop!(pair, mesh, BCs, φ, args...)
    (; faces, cells) = mesh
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
        is_connection(BC) || _zero_faces!(phif, patch_faces(BC))
    end
end
_zero_faces!(phif::FaceScalarField, r) = fill!(view(phif.values, r), 0)

# zero in the cells of the faces of each patch of BCs for which pred(patch) holds
function zero_patch_cells!(pred, φ::ScalarField, mesh, BCs)
    for BC ∈ BCs
        pred(BC) && launch!(_zero_patch_cells!, length(patch_faces(BC)), φ, mesh.boundary_cellsID, patch_faces(BC))
    end
end
@kernel inbounds=true function _zero_patch_cells!(φ, boundary_cellsID, IDs_range)
    i = @index(Global)
    φ[boundary_cellsID[IDs_range[i]]] = 0
end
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

# ∂φ/∂n along the cell centres at face f of cell c1: to the cell c2 across, or to the face value φf on a boundary face
@inline two_point_gradient(φ, φf, f, c1, c2, δ) = ((c1 == c2 ? φf[f] : φ[c2]) - φ[c1])/δ

"""
    map_patches!(g, φf, bcs, mesh)

`φf[f] = g(bc, φf[f], f)` at every boundary face `f` of a patch of `bcs`, `bc` the condition of that patch.
"""
map_patches!(g::G, φf, bcs, mesh) where G = launch!(_map_patches!, length(mesh.boundary_cellsID), g, φf, bcs)

@kernel inbounds=true function _map_patches!(g, φf, bcs)
    f = @index(Global)
    on_patch((bc, i) -> (φf[f] = g(bc, φf[f], f); nothing), bcs, f)
end

# buf = term(fID, c1, c2, delta, faces, args...) per face (c1 = c2 on a boundary face); a connection takes the
# cell across and the pair's cell distance, its partner face `partner` of that value (`-` flux, `identity` value);
# `buf` may be a tuple of fields, `term` then a tuple of values
function face_term!(mesh, buf, term, BCs, args...; partner=-)
    faces = mesh.faces
    foreach(a -> read_ghosts!(mesh, a), args)
    launch!(_face_term!, length(faces), buf, term, faces, args)
    connection_loop!(_term_pair!, mesh, BCs, buf, term, partner, args)
end

@kernel inbounds=true function _face_term!(buf, term, faces, args)
    fID = @index(Global)
    c1, c2 = faces.ownerCells[fID]
    _store!(buf, fID, term(fID, c1, c2, faces.delta[fID], faces, args...))
end

@inline function _term_pair!(fID, pfID, cID, pcID, transform, faces, cells, buf, term, partner, args)
    _, Δ = connection_distance(faces, cells, fID, cID, pcID, transform)
    v = term(fID, cID, pcID, Δ, faces, args...)
    _store!(buf, fID, v)
    _store!(buf, pfID, _each(partner, v))
end

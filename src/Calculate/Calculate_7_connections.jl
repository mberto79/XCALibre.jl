# NEW SECTION: connection loop over the face pairs of `mesh.connections`

# pair(fID, pfID, cID, pcID, transform, faces, cells, φ, args...) once per face pair of `mesh`: the owning face fID
# of cell cID, its partner face pfID of cell pcID across
function connection_loop!(pair, mesh, φ, args...)
    c = mesh.connections
    isempty(c) || launch!(_connection_loop!, length(c), pair, mesh.faces, mesh.cells, c, (φ, args...))
    nothing
end

@kernel inbounds=true function _connection_loop!(pair, faces, cells, c, args)
    k = @index(Global)
    fID, pfID = c.face[k], c.partner[k]
    pair(fID, pfID, faces.ownerCells[fID][1], faces.ownerCells[pfID][1], c.transform[k], faces, cells, args...)
end

# zero on boundary faces; a connection is an interior face
function zero_boundary_faces!(phif, mesh)
    values, pair = arrays(phif), mesh.connections.pair
    foreach_face(mesh.boundary_cellsID) do f
        @inbounds is_paired(pair, f) || foreach(v -> (v[f] = zero(eltype(v)); nothing), values)
    end
end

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

# NEW SECTION: face terms that difference the two cells of a face

# ∂φ/∂n along the cell centres at `face`: to the cell across, or to the face value φf on a boundary face
@inline two_point_gradient(φ, φf, face) = ((joins_cells(face) ? φ[face.N] : φf[face.id]) - φ[face.P])/face.delta

"""
    map_patches!(g, φf, bcs, mesh)

`φf[f] = g(bc, φf[f], f)` at every boundary face `f` of a patch of `bcs`, `bc` the condition of that patch. The faces
of a connection are interior faces and keep their value.
"""
map_patches!(g::G, φf, bcs, mesh) where G = launch!(_map_patches!, length(mesh.boundary_cellsID), g, φf, unconnected(bcs))

@kernel inbounds=true function _map_patches!(g::G, φf, bcs) where G
    f = @index(Global)
    on_patch((bc, i) -> (φf[f] = g(bc, φf[f], f); nothing), bcs, f)
end

# buf = term(face, args...) per face, `face` an `OrientedFace` from its owner (`joins_cells(face)` false on a boundary face)
# or the `ConnectionFace` of a pair, whose partner face takes `partner` of the value (`-` flux, `identity` value);
# `buf` may be a tuple of fields, `term` then a tuple of values. With `boundary=true` the
# boundary faces are `BoundaryFace`s, in a kernel of their own: on a GPU the code of the conditions would slow every face
function face_term!(mesh, buf, term, args...; partner=-, boundary=false)
    (; faces, cells) = mesh
    (; pair) = mesh.connections
    foreach(a -> read_ghosts!(mesh, a), args)
    nb = boundary ? length(mesh.boundary_cellsID) : 0
    launch!(_face_term!, length(faces) - nb, buf, term, owner_face, faces, cells, pair, nb, args)
    boundary && launch!(_face_term!, nb, buf, term, boundary_face, faces, cells, pair, 0, args)
    connection_loop!(_term_pair!, mesh, buf, term, partner, args)
end

# the faces of a pair are left to the pair: an in-place term reads them unchanged there
@kernel inbounds=true function _face_term!(buf, term, face_of::S, faces, cells, pair, offset, args) where S
    i = @index(Global)
    fID = i + offset
    is_paired(pair, fID) || _store!(buf, fID, term(face_of(faces, cells, fID), args...))
end
@inline owner_face(faces, cells, fID) = OrientedFace(faces, cells, fID, one(Int8))
@inline boundary_face(faces, cells, fID) = BoundaryFace(faces, fID, faces.ownerCells[fID][1], nothing)

@inline function _term_pair!(fID, pfID, cID, pcID, transform, faces, cells, buf, term, partner, args)
    v = term(ConnectionFace(faces, cells, fID, pfID, cID, pcID, transform), args...)
    _store!(buf, fID, v)
    _store!(buf, pfID, _each(partner, v))
end

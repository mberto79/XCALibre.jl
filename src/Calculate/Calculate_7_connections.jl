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
    pair = mesh.connections.pair
    launch!(_zero_unpaired!, length(mesh.boundary_cellsID), arrays(phif), pair)
end
@kernel inbounds=true function _zero_unpaired!(values, pair)
    f = @index(Global)
    (isempty(pair) || iszero(pair[f])) && foreach(v -> (v[f] = zero(eltype(v)); nothing), values)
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

# the shift of every connection of `mesh` must be perpendicular to `v`, else an ArgumentError naming `what`
function check_shift_perpendicular(mesh, v, what)
    for s ∈ unique(t.distance for t ∈ Array(mesh.connections.transform))
        abs(s⋅v) <= sqrt(eps(eltype(s)))*norm(s)*norm(v) || throw(ArgumentError(
            "the periodic patch pair shifted by $(Vector(s)) is not perpendicular to $what $(Vector(v)): " *
            "both faces of a pair take one value of $what, exact only across a shift perpendicular to it"))
    end
    nothing
end

# NEW SECTION: face terms that difference the two cells of a face

# ∂φ/∂n along the cell centres at `face`: to the cell across, or to the face value φf on a boundary face
@inline two_point_gradient(φ, φf, face) = ((face.P == face.N ? φf[face.id] : φ[face.N]) - φ[face.P])/face.delta

"""
    map_patches!(g, φf, bcs, mesh)

`φf[f] = g(bc, φf[f], f)` at every boundary face `f` of a patch of `bcs`, `bc` the condition of that patch.
"""
map_patches!(g::G, φf, bcs, mesh) where G = launch!(_map_patches!, length(mesh.boundary_cellsID), g, φf, bcs)

@kernel inbounds=true function _map_patches!(g, φf, bcs)
    f = @index(Global)
    on_patch((bc, i) -> (φf[f] = g(bc, φf[f], f); nothing), bcs, f)
end

# buf = term(face, args...) per face, `face` an `OrientedFace` from its owner (`face.P == face.N` on a boundary face)
# or the `ConnectionFace` of a pair, whose partner face takes `partner` of the value (`-` flux, `identity` value);
# `buf` may be a tuple of fields, `term` then a tuple of values
function face_term!(mesh, buf, term, args...; partner=-)
    (; faces, cells) = mesh
    foreach(a -> read_ghosts!(mesh, a), args)
    launch!(_face_term!, length(faces), buf, term, faces, cells, mesh.connections.pair, args)
    connection_loop!(_term_pair!, mesh, buf, term, partner, args)
end

# the faces of a pair are left to the pair: an in-place term reads them unchanged there
@kernel inbounds=true function _face_term!(buf, term, faces, cells, pair, args)
    fID = @index(Global)
    fID <= length(pair) && !iszero(pair[fID]) || _store!(buf, fID, term(OrientedFace(faces, cells, fID, one(Int8)), args...))
end

@inline function _term_pair!(fID, pfID, cID, pcID, transform, faces, cells, buf, term, partner, args)
    v = term(ConnectionFace(faces, cells, fID, cID, pcID, transform), args...)
    _store!(buf, fID, v)
    _store!(buf, pfID, _each(partner, v))
end

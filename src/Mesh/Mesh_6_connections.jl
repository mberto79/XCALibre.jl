export LinearTransform, connect, connected_patches, Conformal

"""
    LinearTransform(distance)

A translation: the point `x` beside the owning face of a connection is `x + distance` beside its partner face.
"""
@kwdef struct LinearTransform{T<:AbstractVector}
    distance::T
end
Adapt.@adapt_structure LinearTransform

"""
    Connections

The face pairs that join two patches of a mesh (periodic patches), `mesh.connections`. Pair `k` joins the owning
face `face[k]` to its partner face `partner[k]`, a point beside the owning face moved by `transform[k]` lying
beside the partner. `pair[f]` of boundary face `f` is `k` on an owning face, `-k` on a partner face and 0 elsewhere.
Operators treat a pair as one interior face between the two cells; the patches stay in `mesh.boundaries`.
"""
struct Connections{VI,VT,P}
    face::VI
    partner::VI
    transform::VT
    pair::VI
    patches::P # (owning, partner) patch names of each connection, host only (`nothing` in a kernel)
end
Adapt.adapt_structure(to, c::Connections) = _adapt_pairs(to, c, c.patches)
Adapt.adapt_structure(to::KernelView, c::Connections) = _adapt_pairs(to, c, nothing)
_adapt_pairs(to, c, patches) = Connections(adapt(to, c.face), adapt(to, c.partner), adapt(to, c.transform), adapt(to, c.pair), patches)

Base.:(==)(a::Connections, b::Connections) = all(f -> getfield(a, f) == getfield(b, f), fieldnames(Connections))
Base.length(c::Connections) = length(c.face)
Base.isempty(c::Connections) = isempty(c.face)

# no pairs (`pair` empty too): `like` an integer array of the mesh
function no_connections(like, ::Type{TF}) where TF
    Connections(similar(like, 0), similar(like, 0), adapt(get_backend(like), LinearTransform{SVector{3,TF}}[]),
        similar(like, 0), NTuple{2,Symbol}[])
end

"""
    connected_patches(mesh)

The `(owning, partner)` patch names of each connection of `mesh`.
"""
connected_patches(mesh) = mesh.connections.patches

"""
    connect(mesh, pairs; tol=1e-7)

`mesh` with the faces of each patch pair `(a, b)` (or `(a, b, tol)`) in `pairs` connected: the faces of `a`, translated
by the shift of the patch centroids, matched to those of `b` within `tol`. Replaces the connections `mesh` had and
shares its other arrays. A rank of a distributed mesh matches the faces it holds (`distribute` keeps pairs together).
"""
function connect(mesh, pairs; tol=1e-7)
    allunique(n for p ∈ pairs for n ∈ (p[1], p[2])) || throw(ArgumentError("connect: a patch belongs to one pair, in $pairs"))
    m = _host_mesh(mesh)
    TI, TF = _get_int(mesh), float_type(mesh)
    nb = length(m.boundary_cellsID)
    face, partner, transform, pair = TI[], TI[], LinearTransform{SVector{3,TF}}[], zeros(TI, nb)
    for p ∈ pairs
        a, b = p[1], p[2]
        ids_a = patch_ids(m, a)
        partners, shift = match_faces(m, a, b; tol=length(p) > 2 ? p[3] : tol)
        for (f, p) ∈ zip(ids_a, partners)
            push!(face, f); push!(partner, p); push!(transform, LinearTransform(shift))
            pair[f], pair[p] = length(face), -length(face)
        end
    end
    backend = _get_backend(mesh)
    _with_connections(mesh, Connections(adapt(backend, face), adapt(backend, partner), adapt(backend, transform),
        adapt(backend, isempty(face) ? TI[] : pair), NTuple{2,Symbol}[(p[1], p[2]) for p ∈ pairs]))
end

"""
    match_faces(mesh, a, b; tol=1e-7) -> (partners, shift)

The face of patch `b` matching each face of patch `a` (in patch order), and the shift of the centroid of `a` onto
that of `b`: the faces of `a` moved by it lie within `tol` of their partners. An error when a face has no partner.
"""
function match_faces(mesh, a::Symbol, b::Symbol; tol=1e-7)
    faces = mesh.faces
    TI, TF = _get_int(mesh), float_type(mesh)
    ids_a, ids_b = patch_ids(mesh, a), patch_ids(mesh, b)
    n = length(ids_a)
    length(ids_b) == n || error("Periodic mismatch: patch $a has $n faces, but $b has $(length(ids_b))")
    n == 0 && return TI[], zero(SVector{3,TF}) # a rank holding no face of the pair
    centres_a = [faces.centre[f] for f ∈ ids_a]
    centres_b = [faces.centre[f] for f ∈ ids_b]
    shift = sum(centres_b)/n - sum(centres_a)/n
    @info "Translating patches by $shift"
    targets = centres_a .+ Ref(shift)
    matches = match_points(targets, centres_b; tol)
    i = findfirst(iszero, matches)
    isnothing(i) || error("Periodic mismatch at face $i.\nTarget: $(targets[i])\nNo match found closer than tolerance $tol")
    TI[ids_b[j] for j ∈ matches], shift
end

# the index in `points` of the one nearest each target, closer than `tol`; 0 where there is none
function match_points(targets, points; tol)
    matches = zeros(Int, length(targets))
    (isempty(targets) || isempty(points)) && return matches
    # both sorted along the axis of largest extent, then a search of a window of width tol
    axis = argmax(maximum(targets) - minimum(targets))
    order, sorted = sortperm(points; by=p -> p[axis]), sort(points; by=p -> p[axis])
    start = 1
    for i ∈ sortperm(targets; by=p -> p[axis])
        t = targets[i]
        while start <= length(sorted) && sorted[start][axis] < t[axis] - tol
            start += 1
        end
        best = oftype(tol, Inf)
        for j ∈ start:length(sorted)
            sorted[j][axis] - t[axis] > tol && break
            d = norm(t - sorted[j])
            d < tol && d < best && ((best, matches[i]) = (d, order[j]))
        end
    end
    matches
end

# NEW SECTION: the faces of a patch across an interface between two meshes

"""
    Conformal(; tol=1e-3)

The face map of an interface whose two patches have the same faces: each face takes the one of the other patch whose
centre is closer than `tol` times the size of the smallest face, facing it.
"""
@kwdef struct Conformal
    tol::Float64 = 1e-3
end

# the values of the other patch on the faces of this one: face i takes that of its face from[i]
struct FaceMap{VI}
    from::VI
end

"""
    face_map(how, to, faces, from, faces_from)

The map that brings a value per face of the patch `faces_from` of the mesh `from` to the patch `faces` of the mesh `to`
(`map_faces!`). `how` is the `map` of the interface. On distributed meshes the two faces may be on two ranks.
"""
function face_map(how::Conformal, to, faces, from, faces_from)
    matches = facing_faces(how, patch_geometry(to, faces), patch_geometry(from, faces_from))
    all(!iszero, matches) || throw(ArgumentError(no_facing_face(count(iszero, matches), length(matches))))
    FaceMap(copyto!(similar(to.boundary_cellsID, length(matches)), matches))
end
no_facing_face(n, total) = "$n of $total faces have no face of the other patch on them: a " *
    "Conformal() interface takes two patches with the same faces, in the same place and facing each other"

# the geometry of a patch on the host; `size` the length of its smallest face
function patch_geometry(mesh, faces)
    on_host(a) = Array(view(a, faces))
    (; centres=on_host(mesh.faces.centre), normals=on_host(mesh.faces.normal), areas=on_host(mesh.faces.area),
        dim=_mesh_dim(mesh))
end
# the face of `b` on each face of `a`, 0 where there is none or it does not face it
function facing_faces(how::Conformal, a, b)
    isempty(a.areas) && return Int[]
    matches = match_points(a.centres, b.centres; tol=how.tol*Float64(minimum(a.areas))^(1/(a.dim - 1)))
    faces_it(i, j) = a.normals[i]⋅b.normals[j] < -0.99 && isapprox(a.areas[i], b.areas[j]; rtol=0.01)
    [j != 0 && faces_it(i, j) ? j : 0 for (i, j) ∈ enumerate(matches)]
end

# the face IDs of patch `name`
function patch_ids(mesh, name::Symbol)
    i = boundary_index(mesh.boundaries, name)
    isnothing(i) && throw(ArgumentError("the mesh has no patch $(repr(name)); its patches: " *
        join(repr.(getfield.(get_boundaries(mesh.boundaries), :name)), ", ")))
    get_boundaries(mesh.boundaries)[i].IDs_range
end

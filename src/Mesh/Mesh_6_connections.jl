export LinearTransform, connect, connected_patches, Conformal, PatchPair, Across, rotate

# NEW SECTION: the motion between the two patches of a connection

"""
    LinearTransform(distance)
    LinearTransform(rotation, distance)

The motion of the owning face of a connection onto its partner face: the point `x` beside the one is `rotation*x + distance`
beside the other. A translation has the rotation `I`.
"""
struct LinearTransform{R,T<:AbstractVector}
    rotation::R
    distance::T
end
LinearTransform(distance) = LinearTransform(I, distance)
Adapt.@adapt_structure LinearTransform
const Turn{R<:SMatrix} = LinearTransform{R}

Base.inv(t::LinearTransform) = LinearTransform(t.rotation', -rotate(t.rotation', t.distance))

# a point beside the owning face moved beside the partner face, and back
@inline to_partner(t::LinearTransform, x) = rotate(t.rotation, x) + t.distance
@inline to_owner(t::LinearTransform, x) = rotate(t.rotation', x - t.distance)
# how far the motion back carries the point x beside the partner face
@inline displacement(t::LinearTransform, x) = t.distance
@inline displacement(t::Turn, x) = x - to_owner(t, x)

"""
    rotate(R, q)

The number, vector or tensor `q` (or each of a tuple) turned by the rotation `R`: `q`, `R q` or `R q Rᵀ`.
"""
@inline rotate(::UniformScaling, q) = q
@inline rotate(R::SMatrix, q::Number) = q
@inline rotate(R::SMatrix, q::SVector{3}) = R*q
@inline rotate(R::SMatrix, q::SMatrix{3,3}) = R*q*R'
@inline rotate(R::SMatrix, q::Tuple) = map(x -> rotate(R, x), q)

"""
    Across(id, rotation)

The index of a cell or face beyond a connection that turns: `φ[j]` is its value in the axes of this side, `φ[j] = v` stores
a value given in them. Beyond a translation the index is `id` itself.
"""
struct Across{I,R}
    id::I
    rotation::R # from the axes there to those here
end
@inline across(id, ::UniformScaling) = id
@inline across(id, R) = Across(id, R)
@inline local_index(j) = j
@inline local_index(j::Across) = j.id
Base.@propagate_inbounds Base.getindex(a::AbstractArray{<:Number}, j::Across) = a[j.id]
Base.@propagate_inbounds Base.setindex!(a::AbstractArray{<:Number}, v, j::Across) = (a[j.id] = v)

"""
    PatchPair(patch1, patch2; tol=1e-7, axis=nothing, origin=(0, 0, 0))

Two patches with the same faces, `patch1` moved onto `patch2` (to `tol`) by a translation, or by a turn about the `axis`
through `origin`, its angle and any shift along the axis taken from the patches. What `Periodic(a, b)` gives.
"""
struct PatchPair{T,A,O}
    patch1::Symbol
    patch2::Symbol
    tol::T
    axis::A
    origin::O
end
PatchPair(patch1, patch2; tol=1e-7, axis=nothing, origin=(0.0, 0.0, 0.0)) =
    PatchPair(patch1, patch2, tol, isnothing(axis) ? nothing : _unit(axis), SVector{3,Float64}(origin))
_unit(axis) = (n = SVector{3,Float64}(axis); norm(n) > 0 ? normalize(n) : throw(ArgumentError("the axis of a periodic pair is a non-zero vector")))
_patch_pair(p::PatchPair, tol) = p
_patch_pair(p::Tuple, tol) = PatchPair(p[1], p[2]; tol=length(p) > 2 ? p[3] : tol)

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
    Connections(similar(like, 0), similar(like, 0), adapt(get_backend(like), _transforms(false, TF)), similar(like, 0),
        NTuple{2,Symbol}[])
end
_transforms(turn, ::Type{TF}) where TF = LinearTransform{turn ? SMatrix{3,3,TF,9} : typeof(I),SVector{3,TF}}[]

"""
    connected_patches(mesh)

The `(owning, partner)` patch names of each connection of `mesh`.
"""
connected_patches(mesh) = mesh.connections.patches
# whether a connection of `mesh` turns, a property of the type
turns(mesh) = eltype(mesh.connections.transform) <: Turn

"""
    connect(mesh, pairs; tol=1e-7)

`mesh` with the faces of each patch pair in `pairs` connected: `(a, b)`, a translation of `a` onto `b` matched to `tol`, or
`Periodic(a, b; axis, origin, tol)`, which may turn about an axis. Replaces the connections `mesh` had and shares its other
arrays. A rank of a distributed mesh matches the faces it holds (`distribute` keeps pairs together).
"""
function connect(mesh, pairs; tol=1e-7)
    pairs = [_patch_pair(p, tol) for p ∈ pairs]
    allunique(n for p ∈ pairs for n ∈ (p.patch1, p.patch2)) || throw(ArgumentError("connect: a patch belongs to one pair, in " *
        "$([(p.patch1, p.patch2) for p ∈ pairs])"))
    m = _host_mesh(mesh)
    TI, TF = _get_int(mesh), float_type(mesh)
    nb = length(m.boundary_cellsID)
    turn = any(p -> !isnothing(p.axis), pairs)
    face, partner, transform, pair = TI[], TI[], _transforms(turn, TF), zeros(TI, nb)
    for p ∈ pairs
        partners, motion = match_faces(m, p)
        rotation = turn ? SMatrix{3,3,TF}(motion.rotation) : motion.rotation
        for (f, g) ∈ zip(patch_ids(m, p.patch1), partners)
            push!(face, f); push!(partner, g); push!(transform, LinearTransform(rotation, motion.distance))
            pair[f], pair[g] = length(face), -length(face)
        end
    end
    backend = _get_backend(mesh)
    _with_connections(mesh, Connections(adapt(backend, face), adapt(backend, partner), adapt(backend, transform),
        adapt(backend, isempty(face) ? TI[] : pair), NTuple{2,Symbol}[(p.patch1, p.patch2) for p ∈ pairs]))
end

"""
    match_faces(mesh, pair::PatchPair) -> (partners, motion)

The face of `pair.patch2` matching each face of `pair.patch1` (in patch order), and the motion of the one patch onto the
other: the face centres moved by it lie within `pair.tol` of their partners. An error when a face has no partner.
"""
function match_faces(mesh, pair::PatchPair)
    (; patch1, patch2, tol) = pair
    centre = mesh.faces.centre
    TI, TF = _get_int(mesh), float_type(mesh)
    ids_a, ids_b = patch_ids(mesh, patch1), patch_ids(mesh, patch2)
    n = length(ids_a)
    length(ids_b) == n || error("Periodic mismatch: patch $patch1 has $n faces, but $patch2 has $(length(ids_b))")
    n == 0 && return TI[], LinearTransform(zero(SVector{3,TF})) # a rank holding no face of the pair
    centres_a, centres_b = [centre[f] for f ∈ ids_a], [centre[f] for f ∈ ids_b]
    motion = patch_motion(sum(centres_a)/n, sum(centres_b)/n, pair.axis, pair.origin)
    @info _motion_string(motion, pair)
    targets = [to_partner(motion, x) for x ∈ centres_a]
    matches = match_points(targets, centres_b; tol)
    i = findfirst(iszero, matches)
    isnothing(i) || error("Periodic mismatch at face $i.\nTarget: $(targets[i])\nNo match found closer than tolerance $tol")
    TI[ids_b[j] for j ∈ matches], motion
end

# the motion of the centroid a of a patch onto that of the other, b: a translation, or a turn about an axis with the shift along it
patch_motion(a, b, ::Nothing, origin) = LinearTransform(b - a)
function patch_motion(a, b, axis, origin)
    TF = eltype(a)
    radial(x) = (r = x - origin; r - (r⋅axis)*axis)
    ra, rb = radial(a), radial(b)
    min(norm(ra), norm(rb)) > 1e-9*max(norm(a - origin), norm(b - origin)) ||
        error("Periodic: the centre of a patch lies on the axis $axis through $origin: no angle joins the two")
    R = _rotation(axis, atan(axis⋅(ra × rb), ra⋅rb))
    LinearTransform(SMatrix{3,3,TF}(R), SVector{3,TF}(b - R*a))
end
# the rotation by the angle θ about the unit vector n
function _rotation(n, θ)
    s, c = sincos(θ)
    turned(e) = c*e + s*(n × e) + (1 - c)*(n⋅e)*n
    hcat(turned(SVector(1.0, 0.0, 0.0)), turned(SVector(0.0, 1.0, 0.0)), turned(SVector(0.0, 0.0, 1.0)))
end
_motion_string(t, p) = "Translating patches by $(t.distance)"
_motion_string(t::Turn, p) = "Turning patch $(p.patch1) onto $(p.patch2) by $(round(acosd(clamp((tr(t.rotation) - 1)/2, -1, 1)); digits=6))° about $(p.axis)"

# the shift of each connection once the nodes have moved; its turn is kept
function update_shifts!(mesh)
    c, centre = mesh.connections, mesh.faces.centre
    for (patch, _) ∈ c.patches
        ks = c.pair[patch_ids(mesh, patch)]
        isempty(ks) && continue
        R = c.transform[first(ks)].rotation
        distance = sum(k -> centre[c.partner[k]] - rotate(R, centre[c.face[k]]), ks)/length(ks)
        c.transform[ks] .= Ref(LinearTransform(R, distance))
    end
end

# whether a uniform vector (gravity) is the same on both sides of every connection: a turn keeps only one along its axis
keeps(mesh, v) = !turns(mesh) || all(t -> norm(rotate(t.rotation, v) - v) <= 1e-5*norm(v), Array(mesh.connections.transform))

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

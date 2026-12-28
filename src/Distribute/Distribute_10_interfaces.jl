# NEW SECTION: values across the interface of two distributed regions

# brings the face values of a patch that other ranks may hold: `exchange(width)` makes the schedule of a message width
struct RankFaceMap{F,H}
    exchange::F
    halos::Dict{Int,H}
end

# the surface of a film, of which each rank holds the cells it owns
Mesh.is_side(dm::DistributedMesh, side) = Mesh.is_side(getfield(dm, :mesh), side)
Mesh.on_surface(dm::DistributedMesh) = Mesh.on_surface(getfield(dm, :mesh))
Mesh.SurfaceFaces(dm::DistributedMesh, side::Symbol) = _part_like(dm, Mesh.SurfaceFaces(getfield(dm, :mesh), side))

function Mesh.face_map(how::Conformal, to::DistributedMesh, faces, from::DistributedMesh, faces_from)
    comm = getfield(to, :comm)
    parts = _allgather(patch_geometry(from, faces_from), comm)
    all_faces = (; (k => reduce(vcat, getfield.(parts, k)) for k ∈ (:centres, :normals, :areas))..., first(parts).dim)
    held = [(rank, i) for (rank, p) ∈ enumerate(parts) for i ∈ eachindex(p.areas)]
    matches = facing_faces(how, patch_geometry(to, faces), all_faces)
    unmatched = MPI.Allreduce([count(iszero, matches), length(matches)], +, comm)
    iszero(first(unmatched)) || throw(ArgumentError(no_facing_face(unmatched...)))
    ranks = 1:MPI.Comm_size(comm)
    recvs = [[i for (i, j) ∈ enumerate(matches) if first(held[j]) == r] for r ∈ ranks]
    asked = _allgather([[last(held[matches[i]]) for i ∈ recvs[r]] for r ∈ ranks], comm) # of each rank by each
    sends = [asked[r][MPI.Comm_rank(comm)+1] for r ∈ ranks]
    used = [r for r ∈ ranks if !isempty(sends[r]) || !isempty(recvs[r])]
    RankFaceMap(width -> HaloExchange(to, width, used .- 1, sends[used], recvs[used]), Dict{Int,_halo_type(getfield(to, :mesh))}())
end

function Simulate.map_faces!(to, from, m::RankFaceMap)
    a, b = arrays(to), arrays(from)
    width = length(a)
    halo_exchange!(a, b, get!(() -> m.exchange(width), m.halos, width))
end

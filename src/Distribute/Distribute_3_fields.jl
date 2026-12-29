export DistributedScalarField, DistributedVectorField
export pnorm, pdot, pmean

import XCALibre.Fields: exchange!

# ScalarField on a DistributedMesh paired with its own HaloExchange (on `comm`, which may differ from the mesh's)
struct DistributedScalarField{F<:ScalarField,H<:HaloExchange}
    field::F
    halo::H
    n_owned::Int
end
DistributedScalarField(dmesh::DistributedMesh; comm=getfield(dmesh, :comm)) =
    DistributedScalarField(ScalarField(dmesh), HaloExchange(dmesh, 1; comm), n_owned_cells(dmesh))

# VectorField on a DistributedMesh paired with a 3-wide HaloExchange
struct DistributedVectorField{F<:VectorField,H<:HaloExchange}
    field::F
    halo::H
    n_owned::Int
end
DistributedVectorField(dmesh::DistributedMesh; comm=getfield(dmesh, :comm)) =
    DistributedVectorField(VectorField(dmesh), HaloExchange(dmesh, 3; comm), n_owned_cells(dmesh))

const DistributedField = Union{DistributedScalarField,DistributedVectorField}

exchange!(df::DistributedField) = (halo_exchange!(df.field, df.halo); nothing)

# one halo schedule per mesh and message width, built at its first exchange and shared by every field
_width(x) = length(arrays(x))
_halo(dm::DistributedMesh, width) = get!(() -> HaloExchange(dm, width), getfield(dm, :halos), width)

exchange!(dm::DistributedMesh, x) = (_width(x) == 0 || halo_exchange!(x, _halo(dm, _width(x))); Fields.exchanged!(x))
# at most 16 arrays a message: a longer tuple loses its element types in the pack kernels
exchange!(dm::DistributedMesh, t::Tuple) = _width(t) <= 16 || length(t) == 1 ?
    (_width(t) == 0 || halo_exchange!(t, _halo(dm, _width(t))); foreach(Fields.exchanged!, t)) :
    (exchange!(dm, t[1:end÷2]); exchange!(dm, t[end÷2+1:end]))

exchange!(dm::DistributedMesh, W::StateField) = exchange!(dm, values(W.fields))

# ghost centres are verbatim copies, so delegation alone leaves ghosts consistent
initialise!(df::DistributedField, value) = initialise!(df.field, value)
initialise!(dm::DistributedMesh, df::DistributedField, f::Function) = initialise!(dm, df.field, f)

# NEW SECTION: ghost consistency check (debug aid, test-only cost)

export check_ghosts

# largest ghost-vs-owner difference of `x` on the distributed mesh `dm` over all ranks; nonzero names a primitive that left ghosts stale
function check_ghosts(dm, x::AbstractScalarField)
    y = ScalarField(dm)
    copyto!(y.values, x.values)
    exchange!(dm, y)
    _ghost_mismatch(y.values, x.values, dm)
end
function check_ghosts(dm, x::AbstractVectorField)
    y = VectorField(dm)
    copyto!(y.x.values, x.x.values); copyto!(y.y.values, x.y.values); copyto!(y.z.values, x.z.values)
    exchange!(dm, y)
    max(_ghost_mismatch(y.x.values, x.x.values, dm), _ghost_mismatch(y.y.values, x.y.values, dm),
        _ghost_mismatch(y.z.values, x.z.values, dm))
end
function _ghost_mismatch(a, b, dm)
    p = getfield(dm, :partition)
    g = p.n_owned+1:p.n_owned+p.n_ghost
    d = maximum(abs.(Array(view(a, g)) .- Array(view(b, g))); init=zero(eltype(a)))
    MPI.Allreduce(d, max, getfield(dm, :comm))
end

# NEW SECTION: global reductions (owned entries only; ghosts never enter reductions)

# reductions below cover owned entries only
pnorm(df::DistributedScalarField) = begin
    n = df.n_owned
    s = sum(abs2, view(df.field.values, 1:n); init=zero(value_type(df.field)))
    sqrt(MPI.Allreduce(s, +, df.halo.comm))
end

pdot(a::DistributedScalarField, b::DistributedScalarField) = begin
    n = a.n_owned
    s = dot(view(a.field.values, 1:n), view(b.field.values, 1:n))
    MPI.Allreduce(s, +, a.halo.comm)
end

pmean(df::DistributedScalarField) = begin
    s = sum(view(df.field.values, 1:df.n_owned); init=zero(value_type(df.field)))
    MPI.Allreduce(s, +, df.halo.comm) / MPI.Allreduce(df.n_owned, +, df.halo.comm)
end

# NEW SECTION: nodes several ranks hold

# what each rank gives, on every rank
_allgather(x, comm) = MPI.bcast(MPI.gather(x, comm; root=0), comm; root=0)

# every node a rank shares lies on one of its processor faces, or on a connection whose far side another rank may
# hold; ranks match nodes by their coordinates, copied unchanged from the undecomposed mesh
function Calculate.shared_nodes(dm::DistributedMesh)
    ranges, face_nodes, coords = Array(dm.face_nodes_range), Array(dm.face_nodes), Array(dm.node_coords)
    pairs = connected_nodes(dm)
    ids = sort!(unique!(append!(Int[n for p ∈ dm.procs for f ∈ p.faces for n ∈ face_nodes[ranges[f]]], (n for (a, b, _) ∈ pairs for n ∈ (a, b)))))
    comm = getfield(dm, :comm)
    everywhere(x) = reduce(vcat, _allgather(x, comm))
    # ranks hold the same node where they hold the same face at it: coordinates alone would join the sides of a baffle
    owners, gid = Array(dm.face_ownerCells), Array(dm.partition.local_to_global)
    Key = Tuple{GlobalInt,GlobalInt,eltype(coords)}
    keys_of = Dict(n => Key[] for n ∈ ids)
    for p ∈ dm.procs, f ∈ p.faces, n ∈ face_nodes[ranges[f]]
        push!(keys_of[n], (minmax(gid[owners[f]]...)..., coords[n]))
    end
    foreach(((n, ks),) -> isempty(ks) && push!(ks, (-1 - MPI.Comm_rank(comm), n, coords[n])), keys_of)
    R = fieldtype(eltype(pairs), 3)
    links = Tuple{Key,Key,R}[(first(keys_of[n]), k, one(R)) for n ∈ ids for k ∈ Iterators.drop(keys_of[n], 1)]
    append!(links, ((first(keys_of[a]), first(keys_of[b]), r) for (a, b, r) ∈ pairs))
    list = sort!(unique(everywhere(reduce(vcat, (keys_of[n] for n ∈ ids); init=Key[]))))
    place = Dict(k => i for (i, k) ∈ enumerate(list))
    links = Tuple{Int,Int,R}[(place[a], place[b], r) for (a, b, r) ∈ everywhere(links)]
    slot, mine = joined(length(list), links), [place[first(keys_of[i])] for i ∈ ids]
    nodes = Dict(r => i for (i, r) ∈ enumerate(sort!(unique(slot))))
    backend = _get_backend(dm)
    (ids=Adapt.adapt(backend, _get_int(dm).(ids)), slots=Int[nodes[slot[i]] for i ∈ mine], n=length(nodes),
        turns=turns(dm) ? NodeTurns(dm, mine, slot, links) : nothing)
end

# NEW SECTION: lists of every rank

# the facets of all ranks in rank order, the cells of the others 0
function Calculate.gather!(dm::DistributedMesh, facets::InterfaceFacets)
    comm = getfield(dm, :comm)
    (; centre, normal, area, cell) = facets
    counts = MPI.Allgather(length(cell), comm)
    mine = Array(cell)
    foreach(list -> _gather_list!(list, counts, comm), (centre, normal, area))
    all = zeros(eltype(mine), sum(counts))
    first = sum(view(counts, 1:MPI.Comm_rank(comm)); init=0)
    copyto!(all, first + 1, mine, 1, length(mine))
    copyto!(resize!(cell, length(all)), all)
    facets
end
function _gather_list!(list, counts, comm)
    all = Vector{eltype(list)}(undef, sum(counts))
    MPI.Allgatherv!(Array(list), MPI.VBuffer(all, counts), comm)
    copyto!(resize!(list, length(all)), all)
end

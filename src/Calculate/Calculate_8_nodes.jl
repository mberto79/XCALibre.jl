export NodeView

# NEW SECTION: node values of cell fields

"""
    NodeView(φ; region, bcs=(), buffer)
    NodeView(φ; mesh, bcs=(), buffer)

The node values of the cell field `φ` (scalar, vector or tensor): `interpolate!(φn)` fills `φn.result`
(a `NodeScalarField`, `NodeVectorField` or `NodeTensorField`), each node the mean of the cells around it,
as ParaView's cell-to-point filter. Nodes of the periodic pairs in `bcs` (a tuple of boundary conditions or
the region's `boundaries`) take the cells on both sides; on a distributed mesh a node takes the cells of
every rank holding it, so `interpolate!` is collective there (with periodic pairs: an error until 0.8.0). A node has one value whichever side or rank
computes it. `buffer` is the node field written (a new one if not given).
"""
struct NodeView{F,R,W,M} <: AbstractField
    field::F
    result::R
    weights::W
    mesh::M
end
NodeView(φ; region=nothing, mesh=region_mesh(region), clock=nothing, bcs=(), buffer=_node_buffer(φ, mesh)) =
    NodeView(φ, buffer, NodeWeights(mesh, bcs), mesh)
_node_buffer(::AbstractScalarField, mesh) = NodeScalarField(mesh)
_node_buffer(::AbstractVectorField, mesh) = NodeVectorField(mesh)
_node_buffer(::AbstractTensorField, mesh) = NodeTensorField(mesh)
Base.@propagate_inbounds Base.getindex(v::NodeView, i::Integer) = v.result[i]

"""
    interpolate!(φn::NodeView)

Fills the bound node values `φn` from its cell field.
"""
function interpolate!(v::NodeView)
    foreach((n, c) -> _node_values!(n.values, c.values, v.weights, v.mesh), _parts(v.result), _parts(v.field))
    nothing
end

_parts(f::AbstractScalarField) = (f,)
_parts(f::AbstractVectorField) = (f.x, f.y, f.z)
_parts(f::AbstractTensorField) = (f.xx, f.xy, f.xz, f.yx, f.yy, f.yz, f.zx, f.zy, f.zz)

# the owned cells' sum at each node, then the sums of other ranks and periodic partners, over the cell count; in
# one pass when a node's cells are all local
function _node_values!(out, vals, w, mesh)
    local_only = isnothing(w.shared) && isnothing(w.groups)
    _node_sums!(out, vals, mesh, local_only ? w.inv : nothing)
    local_only && return nothing
    _combine!(out, w, mesh)
    out .*= w.inv
    nothing
end

_node_sums!(out, vals, mesh, scale) = launch!(_node_sums_kernel!, length(out), out, vals, mesh.node_cells_range,
    mesh.node_cells, n_owned_cells(mesh), scale)

@kernel inbounds=true function _node_sums_kernel!(out, vals, cells_range, node_cells, nowned, scale)
    n = @index(Global)
    s = zero(eltype(out))
    for j ∈ cells_range[n]
        c = node_cells[j]
        c <= nowned && (s += vals[c])
    end
    out[n] = _scaled(s, scale, n)
end
_scaled(s, ::Nothing, n) = s
Base.@propagate_inbounds _scaled(s, scale, n) = s*scale[n]

function _combine!(out, w, mesh)
    isnothing(w.shared) || _shared_sums!(out, w.shared, mesh)
    isnothing(w.groups) || launch!(_group_sums_kernel!, length(w.groups.ptr) - 1, out, w.groups.ptr, w.groups.members)
    nothing
end

# periodic partners take the sum of the group, groups are disjoint
@kernel inbounds=true function _group_sums_kernel!(out, ptr, members)
    g = @index(Global)
    s = zero(eltype(out))
    for k ∈ ptr[g]:ptr[g+1]-1
        s += out[members[k]]
    end
    for k ∈ ptr[g]:ptr[g+1]-1
        out[members[k]] = s
    end
end

# nodes several ranks hold: summed over the ranks in one slot each of a mesh-wide list
function _shared_sums!(out, (; ids, slots, n), mesh)
    buf = zeros(eltype(out), n)
    buf[slots] .= Array(out[ids])
    buf = allreduce(mesh, +, buf)
    out[ids] = adapt(get_backend(out), buf[slots])
    nothing
end

# NEW SECTION: node weights

# 1/(cells around a node, over periodic partners and ranks), 0 at a node with none; the periodic groups and the
# nodes shared with other ranks. ParaView's equal weights: the counts are all a kernel needs
struct NodeWeights{V,G,S}
    inv::V
    groups::G
    shared::S
end

function NodeWeights(mesh, bcs)
    backend = _get_backend(mesh)
    shared = shared_nodes(mesh)
    # a rank may hold a periodic node without its partner's cells: wrong values with no sign until stage 12 connections;
    # decided from the BCs alone, so every rank refuses before the first collective
    isnothing(shared) || all(isnothing ∘ connection, _bc_list(bcs)) || throw(ArgumentError(
        "node values on a distributed mesh with periodic pairs are not supported yet: run in serial"))
    groups = _periodic_groups(mesh, _bc_list(bcs))
    w = NodeWeights(nothing, groups, shared)
    count = KernelAbstractions.zeros(backend, value_type(mesh), length(mesh.nodes))
    unit = fill!(KernelAbstractions.zeros(backend, value_type(mesh), length(mesh.cells)), 1)
    _node_sums!(count, unit, mesh, nothing)
    _combine!(count, w, mesh)
    NodeWeights(map(c -> c > 0 ? inv(c) : zero(c), count), groups, w.shared)
end

_bc_list(bcs::NamedTuple) = Tuple(Iterators.flatten(values(bcs)))
_bc_list(::Nothing) = ()
_bc_list(bcs) = Tuple(bcs)

"""
    shared_nodes(mesh)

The nodes of `mesh` other ranks hold too, `(; ids, slots, n)`: local node ids, their slot in a
mesh-wide list of `n` shared nodes; `nothing` on a mesh that is not distributed.
"""
shared_nodes(mesh) = nothing

# nodes joined by the periodic pairs of `bcs`, matched across each pair's shift: groups of two or more (four on
# an edge of a box periodic in two directions), as (ptr, members) on the backend
function _periodic_groups(mesh, bcs)
    pairs = unique(c -> first(c[1]), Iterators.filter(!isnothing, map(connection, bcs)))
    isempty(pairs) && return nothing
    coords, ranges, face_nodes = Array(mesh.node_coords), Array(mesh.face_nodes_range), Array(mesh.face_nodes)
    root = collect(1:length(coords))
    find(a) = root[a] == a ? a : (root[a] = find(root[a]))
    for (IDs, face_map, transform) ∈ pairs
        fmap, shift = Array(face_map), transform.distance
        for (i, fID) ∈ enumerate(IDs), a ∈ face_nodes[ranges[fID]]
            b = argmin(b -> norm(coords[b] - coords[a] - shift), face_nodes[ranges[fmap[i]]])
            root[find(a)] = find(b)
        end
    end
    groups = Dict{Int,Vector{Int}}()
    foreach(a -> push!(get!(groups, find(a), Int[]), a), eachindex(root))
    members = [g for g ∈ values(groups) if length(g) > 1]
    TI = _get_int(mesh)
    ptr = TI.(cumsum([1; length.(members)]))
    backend = _get_backend(mesh)
    (ptr=adapt(backend, ptr), members=adapt(backend, TI.(reduce(vcat, members))))
end

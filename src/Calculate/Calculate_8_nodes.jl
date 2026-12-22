export NodeView

# NEW SECTION: node values of cell fields

"""
    NodeView(φ; region, buffer)
    NodeView(φ; mesh, buffer)

The node values of the cell field `φ` (scalar, vector or tensor): `interpolate!(φn)` fills `φn.result`
(a `NodeScalarField`, `NodeVectorField` or `NodeTensorField`), each node the mean of the cells around it
(equal weights). Nodes of the connections of the mesh (periodic pairs) take the cells on both sides; on a
distributed mesh a node takes the cells of every rank holding it, so `interpolate!` is collective there. A node has one value whichever side or rank
computes it. `buffer` is the node field written (a new one if not given).
"""
struct NodeView{F,R,W,M} <: AbstractField
    field::F
    result::R
    weights::W
    mesh::M
end
NodeView(φ; region=nothing, mesh=region_mesh(region), clock=nothing, buffer=_node_buffer(φ, mesh)) =
    NodeView(φ, buffer, NodeWeights(mesh), mesh)
_node_buffer(::AbstractScalarField, mesh) = NodeScalarField(mesh)
_node_buffer(::AbstractVectorField, mesh) = NodeVectorField(mesh)
_node_buffer(::AbstractTensorField, mesh) = NodeTensorField(mesh)
_node_buffer(::SymmetricTensorField, mesh) = Fields._symmetric(ntuple(_ -> NodeScalarField(mesh), 6)...)
Base.@propagate_inbounds Base.getindex(v::NodeView, i::Integer) = v.result[i]

"""
    interpolate!(φn::NodeView)

Fills the bound node values `φn` from its cell field.
"""
function interpolate!(v::NodeView)
    foreach((n, c) -> _node_values!(n.values, c.values, v.weights, v.mesh), Fields.parts(v.result), Fields.parts(v.field))
    nothing
end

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

_node_sums!(out, vals, mesh, scale) = launch!(_sum_node_cells!, length(out), out, vals, mesh.node_cells_range,
    mesh.node_cells, n_owned_cells(mesh), scale)

@kernel inbounds=true function _sum_node_cells!(out, vals, cells_range, node_cells, nowned, scale)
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
    isnothing(w.groups) || launch!(_group_sums!, length(w.groups.ptr) - 1, out, w.groups.ptr, w.groups.members)
    nothing
end

# periodic partners take the sum of the group, groups are disjoint
@kernel inbounds=true function _group_sums!(out, ptr, members)
    g = @index(Global)
    s = zero(eltype(out))
    for k ∈ ptr[g]:ptr[g+1]-1
        s += out[members[k]]
    end
    for k ∈ ptr[g]:ptr[g+1]-1
        out[members[k]] = s
    end
end

# nodes several ranks or both sides of a connection hold: summed in one slot each of a mesh-wide list
function _shared_sums!(out, (; ids, slots, n), mesh)
    buf = zeros(eltype(out), n)
    foreach((s, v) -> buf[s] += v, slots, Array(out[ids]))
    buf = allreduce(mesh, +, buf)
    out[ids] = adapt(get_backend(out), buf[slots])
    nothing
end

# NEW SECTION: node weights

# 1/(cells around a node, over periodic partners and ranks), 0 at a node with none; the periodic groups and the
# nodes shared with other ranks; with equal weights the counts are all a kernel needs
struct NodeWeights{V,G,S}
    inv::V
    groups::G
    shared::S
end

function NodeWeights(mesh)
    backend = _get_backend(mesh)
    shared = shared_nodes(mesh)
    groups = isnothing(shared) ? _node_groups(mesh) : nothing # on ranks the shared slots join the connections too
    w = NodeWeights(nothing, groups, shared)
    count = KernelAbstractions.zeros(backend, value_type(mesh), length(mesh.nodes))
    unit = fill!(KernelAbstractions.zeros(backend, value_type(mesh), length(mesh.cells)), 1)
    _node_sums!(count, unit, mesh, nothing)
    _combine!(count, w, mesh)
    NodeWeights(map(c -> c > 0 ? inv(c) : zero(c), count), groups, w.shared)
end

"""
    shared_nodes(mesh)

The nodes of `mesh` other ranks or the far side of a connection hold too, `(; ids, slots, n)`: local node ids, their
slot in a mesh-wide list of `n`, one slot for nodes joined by connections; `nothing` on a mesh that is not distributed.
"""
shared_nodes(mesh) = nothing

# (a, b) of the nodes the connections of `mesh` join, matched across each pair's shift
function connected_nodes(mesh)
    c = adapt(CPU(), mesh.connections)
    coords, ranges, face_nodes = Array(mesh.node_coords), Array(mesh.face_nodes_range), Array(mesh.face_nodes)
    Tuple{Int,Int}[(a, argmin(b -> norm(coords[b] - coords[a] - transform.distance), face_nodes[ranges[pfID]]))
        for (fID, pfID, transform) ∈ zip(c.face, c.partner, c.transform) for a ∈ face_nodes[ranges[fID]]]
end

# per item of 1:n, one item standing for all those `pairs` join
function joined(n, pairs)
    root = collect(1:n)
    find(a) = root[a] == a ? a : (root[a] = find(root[a]))
    foreach(((a, b),) -> root[find(a)] = find(b), pairs)
    find.(1:n)
end

# the joined nodes in groups of two or more (four on an edge of a box periodic in two directions), as (ptr, members)
# on the backend
function _node_groups(mesh)
    isempty(mesh.connections) && return nothing
    groups = Dict{Int,Vector{Int}}()
    foreach(((a, r),) -> push!(get!(groups, r, Int[]), a), enumerate(joined(length(mesh.node_coords), connected_nodes(mesh))))
    members = [g for g ∈ values(groups) if length(g) > 1]
    TI = _get_int(mesh)
    ptr = TI.(cumsum([1; length.(members)]))
    backend = _get_backend(mesh)
    (ptr=adapt(backend, ptr), members=adapt(backend, TI.(reduce(vcat, members))))
end

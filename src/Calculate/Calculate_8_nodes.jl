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
_node_buffer(φ::Pointwise, mesh) = value_like(φ) isa Number ? NodeScalarField(mesh) : NodeVectorField(mesh)
_node_buffer(::AbstractVectorField, mesh) = NodeVectorField(mesh)
_node_buffer(::AbstractTensorField, mesh) = NodeTensorField(mesh)
_node_buffer(::SymmetricTensorField, mesh) = Fields._symmetric(ntuple(_ -> NodeScalarField(mesh), 6)...)
Base.@propagate_inbounds Base.getindex(v::NodeView, i::Integer) = v.result[i]
Base.length(v::NodeView) = length(v.result)
Adapt.adapt_structure(a::KernelView, v::NodeView) = Adapt.adapt(a, v.result)
its_values(v::NodeView) = v.result
refresh!(v::NodeView) = interpolate!(v)

"""
    interpolate!(φn::NodeView)

Fills the bound node values `φn` from its cell field.
"""
function interpolate!((; result, field, weights, mesh)::NodeView)
    # the owned cells' sum at each node, then the sums of other ranks and periodic partners, over the cell count; in one
    # pass when a node's cells are all local
    local_only = isnothing(weights.shared) && isnothing(weights.groups)
    foreach((n, c) -> _node_sums!(n.values, c.values, mesh, local_only ? weights.inv : nothing), Fields.parts(result), Fields.parts(field))
    local_only && return nothing
    _combine!(result, weights, mesh)
    foreach(n -> n.values .*= weights.inv, Fields.parts(result))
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
    isnothing(w.groups) || launch!(_group_sums!, length(w.groups.ptr) - 1, out, w.groups.ptr, w.groups.members, w.groups.turns)
    nothing
end

# periodic partners take the sum of the group, groups are disjoint
@kernel inbounds=true function _group_sums!(out, ptr, members, turns)
    g = @index(Global)
    s = zero(out[members[ptr[g]]])
    for k ∈ ptr[g]:ptr[g+1]-1
        s += to_root(turns, k, out[members[k]])
    end
    for k ∈ ptr[g]:ptr[g+1]-1
        out[members[k]] = from_root(turns, k, s)
    end
end

# the value at node k of a list in the axes of the node standing for its group, and the sum of the group in those of node k
struct NodeTurns{V}
    to_root::V
    quarter::V
end
Adapt.@adapt_structure NodeTurns
@inline to_root(::Nothing, k, v) = v
@inline from_root(::Nothing, k, s) = s
@inline to_root(t::NodeTurns, k, v) = rotate(t.to_root[k], v)
@inline function from_root(t::NodeTurns, k, s)
    Q = t.quarter[k]
    half = (s + rotate(Q*Q, s))/2
    rotate(t.to_root[k]', (half + rotate(Q, half))/2)
end
# those of the items `list`, joined by `links` to the items `root`
function NodeTurns(mesh, list, root, links)
    backend = _get_backend(mesh)
    to_root, quarter = turns_to_root(root, links)
    NodeTurns(adapt(backend, [to_root[a] for a ∈ list]), adapt(backend, [quarter[root[a]] for a ∈ list]))
end

# nodes several ranks or both sides of a connection hold: summed in one slot each of a mesh-wide list
function _shared_sums!(out, (; ids, slots, n, turns), mesh)
    here = similar(ids, _value_type(out), length(ids))
    foreach_cell(k -> here[k] = to_root(turns, k, out[ids[k]]), here)
    buf = zeros(eltype(here), n)
    foreach((s, v) -> buf[s] += v, slots, Array(here))
    F = eltype(eltype(here))
    buf = reinterpret(eltype(here), allreduce(mesh, +, collect(reinterpret(F, buf))))
    copyto!(here, buf[slots])
    foreach_cell(k -> out[ids[k]] = from_root(turns, k, here[k]), here)
    nothing
end
_value_type(a::AbstractArray) = eltype(a)
_value_type(φ::AbstractScalarField) = value_type(φ)
_value_type(φ::AbstractVectorField) = SVector{3,value_type(φ)}
_value_type(φ::AbstractTensorField) = SMatrix{3,3,value_type(φ),9}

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

The nodes of `mesh` other ranks or the far side of a connection hold too, `(; ids, slots, n, turns)`: local node ids, their
slot in a mesh-wide list of `n`, one slot for nodes joined by connections, and the rotations between them; `nothing` on a
mesh that is not distributed.
"""
shared_nodes(mesh) = nothing

# (a, b, R) of the nodes the connections of `mesh` join, R the rotation from the axes of a to those of b
function connected_nodes(mesh)
    c = adapt(CPU(), mesh.connections)
    coords, ranges, face_nodes = Array(mesh.node_coords), Array(mesh.face_nodes_range), Array(mesh.face_nodes)
    R = fieldtype(eltype(c.transform), :rotation)
    Tuple{Int,Int,R}[(a, argmin(b -> norm(coords[b] - to_partner(t, coords[a])), face_nodes[ranges[pfID]]), t.rotation)
        for (fID, pfID, t) ∈ zip(c.face, c.partner, c.transform) for a ∈ face_nodes[ranges[fID]]]
end

# the joined nodes in groups of two or more (four on an edge of a box periodic in two directions), as (ptr, members)
# on the backend
function _node_groups(mesh)
    isempty(mesh.connections) && return nothing
    links = connected_nodes(mesh)
    root, groups = joined(length(mesh.node_coords), links), Dict{Int,Vector{Int}}()
    foreach(((a, r),) -> push!(get!(groups, r, Int[]), a), enumerate(root))
    on_axis = turns(mesh) ? Set(a for (a, b, _) ∈ links if a == b) : Set{Int}() # one node beside both patches
    members = [g for g ∈ values(groups) if length(g) > 1 || only(g) ∈ on_axis]
    list, TI, backend = reduce(vcat, members), _get_int(mesh), _get_backend(mesh)
    (ptr=adapt(backend, TI.(cumsum([1; length.(members)]))), members=adapt(backend, TI.(list)),
        turns=turns(mesh) ? NodeTurns(mesh, list, root, links) : nothing)
end

export Node, Boundary, Cell
export Face2D, Face3D
export Mesh2, Mesh3
export AbstractDomain, AbstractMesh
export AbstractWriter, VTK, OpenFOAM
export MeshLocation, AtCell, AtNode, AtPatch

"""
    AbstractDomain

What a region is discretised on. Today's unstructured meshes are the only kind (`AbstractMesh`);
a lattice or a particle set would be another.
"""
abstract type AbstractDomain end
abstract type AbstractMesh <: AbstractDomain end
nonvalue(@nospecialize(T::Type{<:AbstractMesh})) = true

"""
    struct Node{SV3<:SVector{3,<:Real}, UR<:UnitRange{<:Integer}}
        coords::SV3     # node coordinates
        cells_range::UR # range to access neighbour cells in Mesh3.node_cells
    end
"""
struct Node{SV3<:SVector{3,<:Real}, UR<:UnitRange{<:Integer}}
    coords::SV3     # node coordinates
    cells_range::UR # range to access neighbour cells in Mesh3.node_cells
end
Adapt.@adapt_structure Node


"""
    struct Boundary{S<:Symbol, UR<:UnitRange{<:Integer}}
        name::S         # Boundary patch name
        IDs_range::UR   # range to access boundary info (faces and boundary_cellsID)
    end
"""
struct Boundary{S<:Symbol, UR<:UnitRange{<:Integer}}
    name::S         # Boundary patch name
    IDs_range::UR   # range to access boundary info (faces and boundary_cellsID)
end
Adapt.@adapt_structure Boundary


"""
    struct Cell{F<:Real, SV3<:SVector{3,F},UR<:UnitRange{<:Integer}}
        centre::SV3     # coordinate of cell centroid
        volume::F       # cell volume
        nodes_range::UR # range to access cell nodes in Mesh3.cell_nodes
        faces_range::UR # range to access cell faces info (faces, neighbours cells, etc.)
    end
"""
struct Cell{F<:Real, SV3<:SVector{3,F},UR<:UnitRange{<:Integer}}
    centre::SV3     # coordinate of cell centroid
    volume::F       # cell volume
    nodes_range::UR # range to access cell nodes in Mesh3.cell_nodes
    faces_range::UR # range to access cell faces info (faces, neighbours cells, etc.)
end
Adapt.@adapt_structure Cell

# dispatch on ::Type{} so TI and TF may differ and the result type is inferable
Cell(::Type{TI}, ::Type{TF}) where {TI<:Integer, TF<:Real} = begin
    Cell(
        SVector{3,TF}(0.0,0.0,0.0),
        zero(TF),
        UnitRange{TI}(0,0),
        UnitRange{TI}(0,0)
        )
end


# 2D and 3D Face types

struct Face2D{
    F<:Real, 
    SV2<:SVector{2,<:Integer},
    SV3<:SVector{3,F}, 
    UR<:UnitRange{<:Integer}
    }

    nodes_range::UR
    ownerCells::SV2
    centre::SV3
    normal::SV3
    e::SV3
    area::F
    delta::F
    weight::F
end
Adapt.@adapt_structure Face2D


"""
    struct Face3D{
        F<:Real, 
        SV2<:SVector{2,<:Integer},
        SV3<:SVector{3,F}, 
        UR<:UnitRange{<:Integer}
        }
        
        nodes_range::UR # range to access face nodes in Mesh3.face_nodes
        ownerCells::SV2 # IDs of face owner cells (always 2)
        centre::SV3     # coordinates of face centre
        normal::SV3     # face normal unit vector
        e::SV3          # unit vector in the direction between owner cells
        area::F         # face area
        delta::F        # distance between owner cells centres (boundary: cell centre to nearest face point)
        weight::F       # linear interpolation weight
    end
"""
struct Face3D{
    F<:Real, 
    SV2<:SVector{2,<:Integer},
    SV3<:SVector{3,F}, 
    UR<:UnitRange{<:Integer}
    }
    
    nodes_range::UR # range to access face nodes in Mesh3.face_nodes
    ownerCells::SV2 # IDs of face owner cells (always 2)
    centre::SV3     # coordinates of face centre
    normal::SV3     # face normal unit vector
    e::SV3          # unit vector in the direction between owner cells
    area::F         # face area
    delta::F        # distance between owner cells centres (boundary: cell centre to nearest face point)
    weight::F       # linear interpolation weight
end
Adapt.@adapt_structure Face3D

# dispatch on ::Type{} so TI and TF may differ and the result type is inferable
Face3D(::Type{TI}, ::Type{TF}) where {TI<:Integer, TF<:Real} = begin
    Face3D(
        UnitRange{TI}(0,0),
        SVector{2,TI}(0,0),
        SVector{3,TF}(0.0,0.0,0.0),
        SVector{3,TF}(0.0,0.0,0.0),
        SVector{3,TF}(0.0,0.0,0.0),
        zero(TF),
        zero(TF),
        zero(TF)
    )
end

# 2D and 3D Mesh types

# NEW SECTION: element arrays stored per field so kernels move only the columns they read
# Same-typed columns share one type parameter to keep mesh-carrying types small for inference.

struct FaceArrays{T<:Union{Face2D,Face3D}, VR, VO, VV, VF} <: AbstractVector{T}
    nodes_range::VR
    ownerCells::VO
    centre::VV
    normal::VV
    e::VV
    area::VF
    delta::VF
    weight::VF
end

struct CellArrays{T<:Cell, VV, VF, VR} <: AbstractVector{T}
    centre::VV
    volume::VF
    nodes_range::VR
    faces_range::VR
end

struct NodeArrays{T<:Node, VV, VR} <: AbstractVector{T}
    coords::VV
    cells_range::VR
end

const ElementArrays = Union{FaceArrays, CellArrays, NodeArrays}

# element type recovered from the columns, so adapt may change their storage freely
FaceArrays{D}(nr::VR, oc::VO, c::VV, n::VV, e::VV, a::VF, d::VF, w::VF) where {D, VR, VO, VV, VF} =
    FaceArrays{D{eltype(a), eltype(oc), eltype(c), eltype(nr)}, VR, VO, VV, VF}(nr, oc, c, n, e, a, d, w)
CellArrays(c::VV, v::VF, nr::VR, fr::VR) where {VV, VF, VR} =
    CellArrays{Cell{eltype(v), eltype(c), eltype(nr)}, VV, VF, VR}(c, v, nr, fr)
NodeArrays(c::VV, r::VR) where {VV, VR} = NodeArrays{Node{eltype(c), eltype(r)}, VV, VR}(c, r)

# a storage change keeps the element type, so it is carried over rather than recomputed
_rewrap(::FaceArrays{T}, c) where T = FaceArrays{T, typeof(c[1]), typeof(c[2]), typeof(c[3]), typeof(c[6])}(c...)
_rewrap(::CellArrays{T}, c) where T = CellArrays{T, typeof(c[1]), typeof(c[2]), typeof(c[3])}(c...)
_rewrap(::NodeArrays{T}, c) where T = NodeArrays{T, typeof(c[1]), typeof(c[2])}(c...)

_columns(x::FaceArrays) = (x.nodes_range, x.ownerCells, x.centre, x.normal, x.e, x.area, x.delta, x.weight)
_columns(x::CellArrays) = (x.centre, x.volume, x.nodes_range, x.faces_range)
_columns(x::NodeArrays) = (x.coords, x.cells_range)
_columns(v::AbstractVector{T}) where T = ntuple(i -> fieldtype(T, i)[getfield(e, i) for e ∈ v], Val(fieldcount(T))) # typed also when empty

_soa(x::ElementArrays) = x
_soa(x::AbstractVector{<:Face2D}) = FaceArrays{Face2D}(_columns(x)...)
_soa(x::AbstractVector{<:Face3D}) = FaceArrays{Face3D}(_columns(x)...)
_soa(x::AbstractVector{<:Cell}) = CellArrays(_columns(x)...)
_soa(x::AbstractVector{<:Node}) = NodeArrays(_columns(x)...)

Base.size(x::ElementArrays) = size(getfield(x, 1))
Base.IndexStyle(::Type{<:ElementArrays}) = IndexLinear()

# one bounds check per element, as for a plain vector; columns share its length
@inline function Base.getindex(x::FaceArrays{T}, i::Int) where T
    @boundscheck checkbounds(x.area, i)
    @inbounds T(x.nodes_range[i], x.ownerCells[i], x.centre[i], x.normal[i], x.e[i], x.area[i], x.delta[i], x.weight[i])
end
@inline function Base.getindex(x::CellArrays{T}, i::Int) where T
    @boundscheck checkbounds(x.volume, i)
    @inbounds T(x.centre[i], x.volume[i], x.nodes_range[i], x.faces_range[i])
end
@inline function Base.getindex(x::NodeArrays{T}, i::Int) where T
    @boundscheck checkbounds(x.coords, i)
    @inbounds T(x.coords[i], x.cells_range[i])
end

Base.@propagate_inbounds function Base.setindex!(x::FaceArrays{T}, v, i::Int) where T
    f = convert(T, v)
    x.nodes_range[i] = f.nodes_range; x.ownerCells[i] = f.ownerCells
    x.centre[i] = f.centre; x.normal[i] = f.normal; x.e[i] = f.e
    x.area[i] = f.area; x.delta[i] = f.delta; x.weight[i] = f.weight
    x
end
Base.@propagate_inbounds function Base.setindex!(x::CellArrays{T}, v, i::Int) where T
    c = convert(T, v)
    x.centre[i] = c.centre; x.volume[i] = c.volume
    x.nodes_range[i] = c.nodes_range; x.faces_range[i] = c.faces_range
    x
end
Base.@propagate_inbounds function Base.setindex!(x::NodeArrays{T}, v, i::Int) where T
    n = convert(T, v)
    x.coords[i] = n.coords; x.cells_range[i] = n.cells_range
    x
end

Base.similar(x::ElementArrays, ::Type{T}, dims::Tuple{Int}) where T = T === eltype(x) ?
    _rewrap(x, map(c -> similar(c, dims), _columns(x))) : similar(getfield(x, 1), T, dims)
Base.copy(x::ElementArrays) = _rewrap(x, map(copy, _columns(x)))
KernelAbstractions.get_backend(x::ElementArrays) = get_backend(getfield(x, 1))

# no closure over `to`: a captured type is stored as its kind and adapt stops inferring
Adapt.adapt_structure(to, x::FaceArrays) = _rewrap(x, (adapt(to, x.nodes_range), adapt(to, x.ownerCells),
    adapt(to, x.centre), adapt(to, x.normal), adapt(to, x.e), adapt(to, x.area), adapt(to, x.delta), adapt(to, x.weight)))
Adapt.adapt_structure(to, x::CellArrays) = _rewrap(x, (adapt(to, x.centre), adapt(to, x.volume),
    adapt(to, x.nodes_range), adapt(to, x.faces_range)))
Adapt.adapt_structure(to, x::NodeArrays) = _rewrap(x, (adapt(to, x.coords), adapt(to, x.cells_range)))

# no cell in a group: the cell-to-group array of a mesh read without groups
_no_groups(like, n) = fill!(similar(like, n), zero(eltype(like)))

# normal signs are only ±1, so one byte each
_nsign(x::AbstractArray{Int8}) = x
_nsign(x::AbstractArray) = Int8.(x)

struct Mesh2{VV, VTF, VR, VO, VI, VS, VB, VG, VF, VC, T, VN} <: AbstractMesh
    cell_centre::VV      # cell centroid coordinates
    cell_volume::VTF     # cell volumes
    cell_nodes_range::VR # range of each cell's nodes in cell_nodes
    cell_faces_range::VR # range of each cell's interior faces in cell_faces, cell_neighbours, cell_nsign
    cell_sides::VR       # the same with the boundary faces of the cell, which follow the interior ones (derived)
    cell_nodes::VI       # node IDs of each cell
    cell_faces::VI       # face IDs of each cell, interior ones first
    cell_neighbours::VI  # cell ID across each cell face, the cell itself across a boundary face
    cell_nsign::VS       # face normal sign per cell face (1 or -1)
    face_nodes_range::VR # range of each face's nodes in face_nodes
    face_ownerCells::VO  # owner cell ID pair of each face (equal on boundary faces)
    face_centre::VV      # face centre coordinates
    face_normal::VV      # face unit normals
    face_e::VV           # unit vectors between owner cell centres (boundary: from cell to face centre, over face_delta)
    face_area::VTF       # face areas
    face_delta::VTF      # distance between owner cell centres (boundary: cell centre to nearest face point)
    face_weight::VTF     # linear interpolation weights
    face_nodes::VI       # node IDs of each face
    face_gDiff::VTF      # Laplacian face coefficient (derived, see `_gDiff`)
    boundaries::VB       # boundary patches
    node_coords::VV      # node coordinates
    node_cells_range::VR # range of each node's cells in node_cells
    node_cells::VI       # cell IDs around each node
    boundary_cellsID::VI # owner cell ID of each boundary face
    boundary_cells::VI   # owner cells of boundary faces, each once (derived)
    boundary_cell_faces_range::VR # range of each boundary cell's faces in boundary_cell_faces
    boundary_cell_faces::VI # boundary face IDs grouped by owner cell, ascending within a cell
    cell_group::VI       # index in `groups` of each cell's cell group, 0 for none
    groups::VG           # cell group names
    face_groups::VF      # `name => faces` of each group of interior faces, host only
    connections::VC      # face pairs joining patches (`Connections`)
    values::Val{T}       # number type of the fields on the mesh, its own float type unless asked for
    cell_normal::VN      # unit normals of the cells of a surface mesh, `nothing` in the x-y plane
    function Mesh2(cells, cell_nodes, cell_faces, cell_neighbours, cell_nsign, faces, face_nodes,
        face_gDiff, boundaries, nodes, node_cells, boundary_cellsID,
        boundary_cells, boundary_cell_faces_range, boundary_cell_faces, cell_sides,
        cell_group=_no_groups(cell_neighbours, length(cells)), groups=Symbol[],
        face_groups=Pair{Symbol,Vector{eltype(cell_neighbours)}}[],
        connections=no_connections(cell_neighbours, eltype(face_gDiff)), values::Val{T}=Val(eltype(face_gDiff)), cell_normal=nothing) where T
        c, f, n, s = _soa(cells), _soa(faces), _soa(nodes), _nsign(cell_nsign)
        fields = (c.centre, c.volume, c.nodes_range, c.faces_range, cell_sides, cell_nodes, cell_faces,
            cell_neighbours, s, f.nodes_range, f.ownerCells, f.centre, f.normal, f.e, f.area, f.delta,
            f.weight, face_nodes, face_gDiff, boundaries, n.coords, n.cells_range, node_cells,
            boundary_cellsID,
            boundary_cells, boundary_cell_faces_range, boundary_cell_faces, cell_group, groups, face_groups, connections, values, cell_normal)
        new{typeof(f.centre), typeof(f.area), typeof(f.nodes_range), typeof(f.ownerCells),
            typeof(cell_nodes), typeof(s), typeof(boundaries), typeof(groups), typeof(face_groups), typeof(connections), T, typeof(cell_normal)}(fields...)
    end
end

@inline Base.getproperty(m::Mesh2, s::Symbol) =
    s === :faces ? FaceArrays{Face2D}(getfield(m, :face_nodes_range), getfield(m, :face_ownerCells),
        getfield(m, :face_centre), getfield(m, :face_normal), getfield(m, :face_e),
        getfield(m, :face_area), getfield(m, :face_delta), getfield(m, :face_weight)) :
    s === :cells ? CellArrays(getfield(m, :cell_centre), getfield(m, :cell_volume),
        getfield(m, :cell_nodes_range), getfield(m, :cell_faces_range)) :
    s === :nodes ? NodeArrays(getfield(m, :node_coords), getfield(m, :node_cells_range)) :
    getfield(m, s)

Adapt.adapt_structure(to, m::Mesh2) = Mesh2(adapt(to, m.cells), adapt(to, m.cell_nodes),
    adapt(to, m.cell_faces), adapt(to, m.cell_neighbours), adapt(to, m.cell_nsign), adapt(to, m.faces),
    adapt(to, m.face_nodes), adapt(to, m.face_gDiff), adapt(to, m.boundaries), adapt(to, m.nodes),
    adapt(to, m.node_cells), adapt(to, m.boundary_cellsID),
    adapt(to, m.boundary_cells), adapt(to, m.boundary_cell_faces_range), adapt(to, m.boundary_cell_faces),
    adapt(to, m.cell_sides), adapt(to, m.cell_group), m.groups, m.face_groups, adapt(to, m.connections), m.values, adapt(to, m.cell_normal))

Mesh2(cells, cell_nodes, cell_faces, cell_neighbours, cell_nsign, faces, face_nodes,
      boundaries, nodes, node_cells, boundary_cellsID, grouping...) =
    _with_outer_faces(cells, cell_faces, cell_neighbours, cell_nsign, boundary_cellsID) do cells, cell_faces, cell_neighbours, cell_nsign, derived...
        Mesh2(cells, cell_nodes, cell_faces, cell_neighbours, cell_nsign, faces, face_nodes, face_gDiff_coefficients(faces), boundaries, nodes, node_cells,
            boundary_cellsID, derived..., grouping...)
    end

"""
    struct Mesh3{VV, VTF, VR, VO, VI, VS, VB, VG, VF, VC, T} <: AbstractMesh

3D unstructured mesh. `Mesh2` has identical fields. Each cell, face and node property is stored as
its own array; `mesh.cells`, `mesh.faces` and `mesh.nodes` return views that index as `Cell`,
`Face3D` and `Node` elements. Boundary faces come first in the face arrays.

```julia
    cell_centre::VV      # cell centroid coordinates
    cell_volume::VTF     # cell volumes
    cell_nodes_range::VR # range of each cell's nodes in cell_nodes
    cell_faces_range::VR # range of each cell's interior faces in cell_faces, cell_neighbours, cell_nsign
    cell_sides::VR       # the same with the boundary faces of the cell, which follow the interior ones (derived)
    cell_nodes::VI       # node IDs of each cell
    cell_faces::VI       # face IDs of each cell, interior ones first
    cell_neighbours::VI  # cell ID across each cell face, the cell itself across a boundary face
    cell_nsign::VS       # face normal sign per cell face (1 or -1)
    face_nodes_range::VR # range of each face's nodes in face_nodes
    face_ownerCells::VO  # owner cell ID pair of each face (equal on boundary faces)
    face_centre::VV      # face centre coordinates
    face_normal::VV      # face unit normals
    face_e::VV           # unit vectors between owner cell centres (boundary: from cell to face centre, over face_delta)
    face_area::VTF       # face areas
    face_delta::VTF      # distance between owner cell centres (boundary: cell centre to nearest face point)
    face_weight::VTF     # linear interpolation weights
    face_nodes::VI       # node IDs of each face
    face_gDiff::VTF      # Laplacian face coefficient (derived, see `_gDiff`)
    boundaries::VB       # boundary patches
    node_coords::VV      # node coordinates
    node_cells_range::VR # range of each node's cells in node_cells
    node_cells::VI       # cell IDs around each node
    boundary_cellsID::VI # owner cell ID of each boundary face
    boundary_cells::VI   # owner cells of boundary faces, each once (derived)
    boundary_cell_faces_range::VR # range of each boundary cell's faces in boundary_cell_faces
    boundary_cell_faces::VI # boundary face IDs grouped by owner cell, ascending within a cell
    cell_group::VI       # index in `groups` of each cell's cell group, 0 for none
    groups::VG           # cell group names
    face_groups::VF      # `name => faces` of each group of interior faces, host only
    connections::VC      # face pairs joining patches (`Connections`)
    values::Val{T}       # number type of the fields on the mesh, its own float type unless asked for
```

A loop over the faces of each cell takes those of `cell_sides[i]` (`faces_around`), one over the boundary cells alone `boundary_cells` and, for each,
its faces in `boundary_cell_faces`: every cell sums its faces in one fixed order, so results do not depend on the thread count or the scheduling.
"""
struct Mesh3{VV, VTF, VR, VO, VI, VS, VB, VG, VF, VC, T} <: AbstractMesh
    cell_centre::VV      # cell centroid coordinates
    cell_volume::VTF     # cell volumes
    cell_nodes_range::VR # range of each cell's nodes in cell_nodes
    cell_faces_range::VR # range of each cell's interior faces in cell_faces, cell_neighbours, cell_nsign
    cell_sides::VR       # the same with the boundary faces of the cell, which follow the interior ones (derived)
    cell_nodes::VI       # node IDs of each cell
    cell_faces::VI       # face IDs of each cell, interior ones first
    cell_neighbours::VI  # cell ID across each cell face, the cell itself across a boundary face
    cell_nsign::VS       # face normal sign per cell face (1 or -1)
    face_nodes_range::VR # range of each face's nodes in face_nodes
    face_ownerCells::VO  # owner cell ID pair of each face (equal on boundary faces)
    face_centre::VV      # face centre coordinates
    face_normal::VV      # face unit normals
    face_e::VV           # unit vectors between owner cell centres (boundary: from cell to face centre, over face_delta)
    face_area::VTF       # face areas
    face_delta::VTF      # distance between owner cell centres (boundary: cell centre to nearest face point)
    face_weight::VTF     # linear interpolation weights
    face_nodes::VI       # node IDs of each face
    face_gDiff::VTF      # Laplacian face coefficient (derived, see `_gDiff`)
    boundaries::VB       # boundary patches
    node_coords::VV      # node coordinates
    node_cells_range::VR # range of each node's cells in node_cells
    node_cells::VI       # cell IDs around each node
    boundary_cellsID::VI # owner cell ID of each boundary face
    boundary_cells::VI   # owner cells of boundary faces, each once (derived)
    boundary_cell_faces_range::VR # range of each boundary cell's faces in boundary_cell_faces
    boundary_cell_faces::VI # boundary face IDs grouped by owner cell, ascending within a cell
    cell_group::VI       # index in `groups` of each cell's cell group, 0 for none
    groups::VG           # cell group names
    face_groups::VF      # `name => faces` of each group of interior faces, host only
    connections::VC      # face pairs joining patches (`Connections`)
    values::Val{T}       # number type of the fields on the mesh, its own float type unless asked for
    function Mesh3(cells, cell_nodes, cell_faces, cell_neighbours, cell_nsign, faces, face_nodes,
        face_gDiff, boundaries, nodes, node_cells, boundary_cellsID,
        boundary_cells, boundary_cell_faces_range, boundary_cell_faces, cell_sides,
        cell_group=_no_groups(cell_neighbours, length(cells)), groups=Symbol[],
        face_groups=Pair{Symbol,Vector{eltype(cell_neighbours)}}[],
        connections=no_connections(cell_neighbours, eltype(face_gDiff)), values::Val{T}=Val(eltype(face_gDiff))) where T
        c, f, n, s = _soa(cells), _soa(faces), _soa(nodes), _nsign(cell_nsign)
        fields = (c.centre, c.volume, c.nodes_range, c.faces_range, cell_sides, cell_nodes, cell_faces,
            cell_neighbours, s, f.nodes_range, f.ownerCells, f.centre, f.normal, f.e, f.area, f.delta,
            f.weight, face_nodes, face_gDiff, boundaries, n.coords, n.cells_range, node_cells,
            boundary_cellsID,
            boundary_cells, boundary_cell_faces_range, boundary_cell_faces, cell_group, groups, face_groups, connections, values)
        new{typeof(f.centre), typeof(f.area), typeof(f.nodes_range), typeof(f.ownerCells),
            typeof(cell_nodes), typeof(s), typeof(boundaries), typeof(groups), typeof(face_groups), typeof(connections), T}(fields...)
    end
end

@inline Base.getproperty(m::Mesh3, s::Symbol) =
    s === :faces ? FaceArrays{Face3D}(getfield(m, :face_nodes_range), getfield(m, :face_ownerCells),
        getfield(m, :face_centre), getfield(m, :face_normal), getfield(m, :face_e),
        getfield(m, :face_area), getfield(m, :face_delta), getfield(m, :face_weight)) :
    s === :cells ? CellArrays(getfield(m, :cell_centre), getfield(m, :cell_volume),
        getfield(m, :cell_nodes_range), getfield(m, :cell_faces_range)) :
    s === :nodes ? NodeArrays(getfield(m, :node_coords), getfield(m, :node_cells_range)) :
    getfield(m, s)

# the mesh with other connections or another value type, sharing every array
_with_connections(m, c) = _rewrapped(m, c, m.values)
_with_values(m, ::Type{T}) where T = _rewrapped(m, m.connections, Val(T))
_rewrapped(m::M, connections, values, embedding=_embedding(m)) where M<:Union{Mesh2,Mesh3} = M.name.wrapper(m.cells, m.cell_nodes, m.cell_faces,
    m.cell_neighbours, m.cell_nsign, m.faces, m.face_nodes, m.face_gDiff, m.boundaries, m.nodes, m.node_cells,
    m.boundary_cellsID, m.boundary_cells, m.boundary_cell_faces_range, m.boundary_cell_faces, m.cell_sides, m.cell_group, m.groups, m.face_groups,
    connections, values, embedding...)
_embedding(m::Mesh2) = (m.cell_normal,)
_embedding(::Mesh3) = ()

Base.propertynames(m::Union{Mesh2,Mesh3}, private::Bool=false) = (:cells, :faces, :nodes, fieldnames(typeof(m))...)

Adapt.adapt_structure(to, m::Mesh3) = Mesh3(adapt(to, m.cells), adapt(to, m.cell_nodes),
    adapt(to, m.cell_faces), adapt(to, m.cell_neighbours), adapt(to, m.cell_nsign), adapt(to, m.faces),
    adapt(to, m.face_nodes), adapt(to, m.face_gDiff), adapt(to, m.boundaries), adapt(to, m.nodes),
    adapt(to, m.node_cells), adapt(to, m.boundary_cellsID),
    adapt(to, m.boundary_cells), adapt(to, m.boundary_cell_faces_range), adapt(to, m.boundary_cell_faces),
    adapt(to, m.cell_sides), adapt(to, m.cell_group), m.groups, m.face_groups, adapt(to, m.connections), m.values)

Mesh3(cells, cell_nodes, cell_faces, cell_neighbours, cell_nsign, faces, face_nodes,
      boundaries, nodes, node_cells, boundary_cellsID, grouping...) =
    _with_outer_faces(cells, cell_faces, cell_neighbours, cell_nsign, boundary_cellsID) do cells, cell_faces, cell_neighbours, cell_nsign, derived...
        Mesh3(cells, cell_nodes, cell_faces, cell_neighbours, cell_nsign, faces, face_nodes, face_gDiff_coefficients(faces), boundaries, nodes, node_cells,
            boundary_cellsID, derived..., grouping...)
    end

Base.show(io::IO, mesh::AbstractMesh) = begin
    if typeof(mesh) <: Mesh2
        meshType = "2D"
    elseif typeof(mesh) <: Mesh3
        meshType = "3D"
    end

    output = 
"""
$meshType Mesh with:
-> $(length(mesh.cells)) cells
-> $(length(mesh.faces)) faces
-> $(length(mesh.nodes)) nodes"""
    print(io, output)
end

# Mesh write output
abstract type AbstractWriter end
"""
    VTK(; binary=true)

VTK output: binary `.vtu` files (appended raw data) by default; `binary=false` writes ASCII (`.vtk` in 2D,
`.vtu` in 3D). Distributed runs always write binary, one `.vtu` piece per rank listed in a `.pvtu` file; so do runs with
several regions, a folder for each and a `.vtm` file per write that opens them together.
"""
struct VTK <: AbstractWriter
    binary::Bool
end
VTK(; binary::Bool=true) = VTK(binary)
struct OpenFOAM <: AbstractWriter end

# NEW SECTION: where a value lives

"""
    MeshLocation

Where values live on a mesh: [`AtCell`](@ref) or [`AtNode`](@ref), passed as `location=` to a
component that can compute at more than one place (`Qcriterion(:U; location=AtNode())`).
"""
abstract type MeshLocation end

"""
    AtCell()

Values at cell centres (the cell fields), a [`MeshLocation`](@ref).
"""
struct AtCell <: MeshLocation end

"""
    AtNode()

Values at mesh nodes, a [`MeshLocation`](@ref): written as point data (VTK) or point fields (OpenFOAM).
"""
struct AtNode <: MeshLocation end

"""
    AtPatch(patch)

Values on the faces of the boundary patch `patch`, a [`MeshLocation`](@ref): written as the patch values of a field
(OpenFOAM) or a surface file of the patch (VTK).
"""
struct AtPatch <: MeshLocation
    patch::Symbol
end

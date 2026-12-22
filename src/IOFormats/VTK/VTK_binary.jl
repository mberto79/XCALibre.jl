# NEW SECTION: binary VTK XML, one UnstructuredGrid piece per rank with its data appended raw

# a DataArray: VTK type names are Julia's (Float64, Float32, Int32, Int64, UInt8)
_vtk_array(name, components, v::AbstractVector{T}) where T =
    VTKArray((String(name), string(nameof(T)), components, collect(reinterpret(UInt8, collect(v)))))

const _BYTE_ORDER = ENDIAN_BOM == 0x04030201 ? "LittleEndian" : "BigEndian"

# binary .vtu of the first `ncells` cells; distributed (`parts` ranks): <name>/<name>_<rank>.vtu listed in <name>.pvtu by
# rank 0; labels in the mesh integer type, points in its float type
function VTKBinaryWriter(mesh, ncells=length(mesh.cells); rank=0, parts=0, region="")
    nodes, cells, cell_nodes = (get_data(a, _get_backend(mesh)) for a ∈ (mesh.nodes, mesh.cells, mesh.cell_nodes))
    I = eltype(cell_nodes)
    owned = view(cells, 1:ncells)
    points = collect(reinterpret(value_type(mesh), [n.coords for n ∈ nodes]))
    conn = I[cell_nodes[i] - 1 for c ∈ owned for i ∈ c.nodes_range]
    offsets = I.(cumsum([length(c.nodes_range) for c ∈ owned]))
    arrays = VTKArray[_vtk_array("", 3, points), _vtk_array("connectivity", 1, conn), _vtk_array("offsets", 1, offsets),
        _vtk_array("types", 1, _cell_types(mesh, owned)), _polyhedra(mesh, ncells, I)...]
    groups = isempty(mesh.groups) ? VTKArray[] :
        [_vtk_array("cellgroup", 1, view(get_data(mesh.cell_group, _get_backend(mesh)), 1:ncells))]
    ext = !isempty(region) ? ".vtm" : parts > 0 ? ".pvtu" : ".vtu"
    VTKBinaryWriter(length(nodes), ncells, arrays, groups, rank, parts, Collection(ext; root=rank == 0), region)
end

_cell_types(::Mesh2, cells) = UInt8[(n = length(c.nodes_range); n == 3 ? 5 : n == 4 ? 9 : 7) for c ∈ cells]
_cell_types(::Mesh3, cells) = fill(UInt8(42), length(cells))

# polyhedra list their faces, oriented out of the cell (stored face nodes point out of the owner)
_polyhedra(::Mesh2, ncells, I) = ()
function _polyhedra(mesh::Mesh3, ncells, I)
    backend = _get_backend(mesh)
    faces, face_nodes = get_data(mesh.faces, backend), get_data(mesh.face_nodes, backend)
    cell_faces = [I[] for _ ∈ 1:ncells]
    for (f, face) ∈ enumerate(faces), c ∈ unique(face.ownerCells)
        c <= ncells && push!(cell_faces[c], f)
    end
    list, offsets = I[], I[]
    for (c, fs) ∈ enumerate(cell_faces)
        push!(list, length(fs))
        for f ∈ fs
            ids = face_nodes[faces[f].nodes_range]
            faces[f].ownerCells[1] == c || (ids = reverse(ids))
            push!(list, length(ids), (ids .- 1)...)
        end
        push!(offsets, length(list))
    end
    (_vtk_array("faces", 1, list), _vtk_array("faceoffsets", 1, offsets))
end

# the first n values of a field (the owned cells, or every node)
_data_array(label, f::WrittenScalar, n) = _vtk_array(label, 1, view(Array(f.values), 1:n))
_data_array(label, f::WrittenVector, n) = _vtk_array(label, 3, _interleave((f.x, f.y, f.z), n))
_data_array(label, f::AbstractTensorField, n) =
    _vtk_array(label, 9, _interleave((f.xx, f.xy, f.xz, f.yx, f.yy, f.yz, f.zx, f.zy, f.zz), n))
_data_array(label, f, n) = throw(ArgumentError("$label: a ScalarField, VectorField or TensorField is written, got $(typeof(f))"))
_interleave(components, n) = vec(permutedims(reduce(hcat, (view(Array(c.values), 1:n) for c ∈ components))))

# `f()` in the folder of the writer's region
_in_folder(f, w) = f()
_in_folder(f, w::VTKBinaryWriter) = isempty(w.region) ? f() : cd(f, mkpath(w.region))

write_results(iteration, time, mesh, w::VTKBinaryWriter, BCs, args...; suffix="") =
    _in_folder(() -> _write_grid(_vtk_name(iteration, time)*suffix, w, args), w)
function _write_grid(name, w, args)
    cells, points = by_location(args)
    data = (cells=[w.cell_arrays; [_data_array(label, field, w.ncells) for (label, field) ∈ cells]],
        points=[_data_array(label, field, w.npoints) for (label, field) ∈ points])
    if w.parts == 0
        _write_piece(name*".vtu", w, data)
    else
        _write_piece(joinpath(mkpath(name), "$(name)_$(w.rank).vtu"), w, data)
        w.rank == 0 && _write_pvtu(name, w, data)
    end
    nothing
end

# the DataArray of `a` in appended data at `offset[]`, which moves past it
function _appended_tag(io, a, offset)
    print(io, "    <DataArray type=\"$(a.type)\"", isempty(a.name) ? "" : " Name=\"$(a.name)\"",
        " NumberOfComponents=\"$(a.components)\" format=\"appended\" offset=\"$(offset[])\"/>\n")
    offset[] += sizeof(UInt64) + length(a.bytes)
end
_appended_data(io, arrays) = foreach(a -> write(io, UInt64(length(a.bytes)), a.bytes), arrays)

function _write_piece(file, w, data)
    offset = Ref(0)
    tag(io, a) = _appended_tag(io, a, offset)
    open(file, "w") do io
        print(io, "<?xml version=\"1.0\"?>\n<VTKFile type=\"UnstructuredGrid\" version=\"1.0\" byte_order=\"$(_BYTE_ORDER)\" ",
            "header_type=\"UInt64\">\n <UnstructuredGrid>\n  <Piece NumberOfPoints=\"$(w.npoints)\" NumberOfCells=\"$(w.ncells)\">\n",
            "   <Points>\n")
        tag(io, w.mesh_arrays[1])
        print(io, "   </Points>\n   <Cells>\n")
        foreach(a -> tag(io, a), view(w.mesh_arrays, 2:length(w.mesh_arrays)))
        print(io, "   </Cells>\n   <CellData>\n")
        foreach(a -> tag(io, a), data.cells)
        print(io, "   </CellData>\n")
        isempty(data.points) || print(io, "   <PointData>\n")
        foreach(a -> tag(io, a), data.points)
        isempty(data.points) || print(io, "   </PointData>\n")
        print(io, "  </Piece>\n </UnstructuredGrid>\n <AppendedData encoding=\"raw\">\n_")
        _appended_data(io, (w.mesh_arrays..., data.cells..., data.points...))
        print(io, "\n </AppendedData>\n</VTKFile>\n")
    end
end

function _write_pvtu(name, w, data)
    open("$(name).pvtu", "w") do io
        print(io, "<?xml version=\"1.0\"?>\n<VTKFile type=\"PUnstructuredGrid\" version=\"1.0\" byte_order=\"$(_BYTE_ORDER)\" ",
            "header_type=\"UInt64\">\n <PUnstructuredGrid GhostLevel=\"0\">\n  <PPoints>\n",
            "   <PDataArray type=\"$(w.mesh_arrays[1].type)\" NumberOfComponents=\"3\"/>\n  </PPoints>\n  <PCellData>\n")
        pdata(a) = print(io, "   <PDataArray type=\"$(a.type)\" Name=\"$(a.name)\" NumberOfComponents=\"$(a.components)\"/>\n")
        foreach(pdata, data.cells)
        print(io, "  </PCellData>\n")
        isempty(data.points) || print(io, "  <PPointData>\n")
        foreach(pdata, data.points)
        isempty(data.points) || print(io, "  </PPointData>\n")
        foreach(r -> print(io, "  <Piece Source=\"$(name)/$(name)_$(r).vtu\"/>\n"), 0:w.parts-1)
        print(io, " </PUnstructuredGrid>\n</VTKFile>\n")
    end
end

# NEW SECTION: patch values as binary VTK PolyData, one file per field and patch (and rank)

_rank_suffix(w::VTKBinaryWriter) = w.parts > 0 ? "_$(w.rank)" : ""
_rank_suffix(w) = ""

function write_patch_values(iteration, time, mesh, w::Union{VTKWriter2D,VTKWriter3D,VTKBinaryWriter}, args...)
    _, _, patches = by_location(args)
    for (label, pf) ∈ patches
        file = _vtk_name(iteration, time) * "_$(label)_$(location(pf).patch)$(_rank_suffix(w)).vtp"
        _in_folder(() -> _write_vtp(file, mesh, pf.faces, [_vtk_array(label, 1, Array(pf.values))]), w)
    end
end

# the faces `faces` of `mesh` (2D: lines, 3D: polygons) with cell data `arrays`
function _write_vtp(file, mesh, faces, arrays)
    backend = _get_backend(mesh)
    nodes, mfaces, face_nodes = map(a -> get_data(a, backend), (mesh.nodes, mesh.faces, mesh.face_nodes))
    I, C = eltype(face_nodes), eltype(mesh.node_coords)
    ids = Vector{I}[face_nodes[mfaces[f].nodes_range] for f ∈ faces] # none on a rank without faces of the patch
    used = sort!(unique(reduce(vcat, ids; init=I[])))
    label = Dict(n => I(i - 1) for (i, n) ∈ enumerate(used))
    points = collect(reinterpret(eltype(C), C[nodes[n].coords for n ∈ used]))
    geometry = [_vtk_array("", 3, points), _vtk_array("connectivity", 1, I[label[n] for f ∈ ids for n ∈ f]),
        _vtk_array("offsets", 1, I.(cumsum(length.(ids))))]
    kind = _mesh_dim(mesh) == 2 ? "Lines" : "Polys"
    offset = Ref(0)
    tag(io, a) = _appended_tag(io, a, offset)
    open(file, "w") do io
        print(io, "<?xml version=\"1.0\"?>\n<VTKFile type=\"PolyData\" version=\"1.0\" byte_order=\"$(_BYTE_ORDER)\" ",
            "header_type=\"UInt64\">\n <PolyData>\n  <Piece NumberOfPoints=\"$(length(used))\" Number", kind == "Lines" ? "OfLines" : "OfPolys",
            "=\"$(length(ids))\">\n   <Points>\n")
        tag(io, geometry[1])
        print(io, "   </Points>\n   <$kind>\n")
        foreach(a -> tag(io, a), geometry[2:3])
        print(io, "   </$kind>\n   <CellData>\n")
        foreach(a -> tag(io, a), arrays)
        print(io, "   </CellData>\n  </Piece>\n </PolyData>\n <AppendedData encoding=\"raw\">\n_")
        _appended_data(io, (geometry..., arrays...))
        print(io, "\n </AppendedData>\n</VTKFile>\n")
    end
end

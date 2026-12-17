# NEW SECTION: binary VTK XML, one UnstructuredGrid piece per rank with its data appended raw

# a DataArray: VTK type names are Julia's (Float64, Float32, Int32, Int64, UInt8)
_vtk_array(name, components, v::AbstractVector{T}) where T =
    VTKArray((String(name), string(nameof(T)), components, collect(reinterpret(UInt8, collect(v)))))

const _BYTE_ORDER = ENDIAN_BOM == 0x04030201 ? "LittleEndian" : "BigEndian"

"""
    VTKBinaryWriter(mesh, ncells=length(mesh.cells); rank=0, parts=0)

Writer of binary `.vtu` files holding the first `ncells` cells of `mesh`. In a distributed run
(`parts` ranks) each rank writes its piece to `<name>/<name>_<rank>.vtu` and rank 0 lists the pieces in
`<name>.pvtu`. Labels and offsets take the mesh integer type, points the mesh float type.
"""
function VTKBinaryWriter(mesh, ncells=length(mesh.cells); rank=0, parts=0)
    nodes, cells, cell_nodes = (get_data(a, _get_backend(mesh)) for a ∈ (mesh.nodes, mesh.cells, mesh.cell_nodes))
    I = eltype(cell_nodes)
    owned = view(cells, 1:ncells)
    points = collect(reinterpret(eltype(first(nodes).coords), [n.coords for n ∈ nodes]))
    conn = I[cell_nodes[i] - 1 for c ∈ owned for i ∈ c.nodes_range]
    offsets = I.(cumsum([length(c.nodes_range) for c ∈ owned]))
    arrays = VTKArray[_vtk_array("", 3, points), _vtk_array("connectivity", 1, conn), _vtk_array("offsets", 1, offsets),
        _vtk_array("types", 1, _cell_types(mesh, owned)), _polyhedra(mesh, ncells, I)...]
    ext = parts > 0 ? ".pvtu" : ".vtu"
    VTKBinaryWriter(length(nodes), ncells, arrays, rank, parts, Collection(ext; root=rank == 0))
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

function write_results(iteration, time, mesh, w::VTKBinaryWriter, BCs, args...; suffix="")
    name = _vtk_name(iteration, time)*suffix
    cells, points = by_location(args)
    data = (cells=[_data_array(label, field, w.ncells) for (label, field) ∈ cells],
        points=[_data_array(label, field, w.npoints) for (label, field) ∈ points])
    if w.parts == 0
        _write_piece(name*".vtu", w, data)
    else
        _write_piece(joinpath(mkpath(name), "$(name)_$(w.rank).vtu"), w, data)
        w.rank == 0 && _write_pvtu(name, w, data)
    end
    nothing
end

function _write_piece(file, w, data)
    offset = Ref(0)
    function tag(io, a)
        print(io, "    <DataArray type=\"$(a.type)\"", isempty(a.name) ? "" : " Name=\"$(a.name)\"",
            " NumberOfComponents=\"$(a.components)\" format=\"appended\" offset=\"$(offset[])\"/>\n")
        offset[] += sizeof(UInt64) + length(a.bytes)
    end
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
        for a ∈ (w.mesh_arrays..., data.cells..., data.points...)
            write(io, UInt64(length(a.bytes)), a.bytes)
        end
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

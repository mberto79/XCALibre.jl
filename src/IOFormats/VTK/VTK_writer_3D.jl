export initialise_writer

# adapt keeps mesh element arrays per field instead of gathering their elements one by one
get_data(arr, backend::KernelAbstractions.GPU) = adapt(Array, arr)

get_data(arr, backend::KernelAbstractions.CPU) = begin
    arr
end

function initialise_writer(format::VTK, mesh::Mesh3, region="")
    (format.binary || !isempty(region)) && return VTKBinaryWriter(mesh; region)
    @info "Initialise writer (Store mesh in host memory)"
    # Extract mesh information (copy to CPU if mesh in GPU format)
    backend = _get_backend(mesh)
    nodes_cpu = get_data(mesh.nodes, backend)
    faces_cpu = get_data(mesh.faces, backend)
    cells_cpu = get_data(mesh.cells, backend)
    cell_nodes_cpu = get_data(mesh.cell_nodes, backend)
    face_nodes_cpu = get_data(mesh.face_nodes, backend)

    # Variables
    nPoints=length(nodes_cpu)
    nCells=length(cells_cpu)
    type="UnstructuredGrid"
    version="1.0"
    format="ascii"
    byte_order="LittleEndian"
    F32="Float64"
    I64="Int64"
    poly=42
    x=0
    y=0

    # Writing constant header information

    header = IOBuffer()
    write(header, """
    <?xml version="$(version)"?>
     <VTKFile type="$(type)" version="$(version)" byte_order="$(byte_order)">
      <UnstructuredGrid>
       <Piece NumberOfPoints="$(nPoints)" NumberOfCells="$(nCells)">
        <Points>
         <DataArray type="$(F32)" NumberOfComponents="3" format="$(format)">
    """)

    for i=1:nPoints
        write(header,"      $(nodes_cpu[i].coords[1]) $(nodes_cpu[i].coords[2]) $(nodes_cpu[i].coords[3])\n")
    end
    write(header,"     </DataArray>\n")
    write(header,"    </Points>\n")
    write(header,"    <Cells>\n")
    write(header,"     <DataArray type=\"$(I64)\" Name=\"connectivity\" format=\"$(format)\">\n")
    for i=1:length(cells_cpu)
        write(header,"      $(join(cell_nodes_cpu[cells_cpu[i].nodes_range[1]:cells_cpu[i].nodes_range[end]].-1," "))\n")
    end
    write(header,"     </DataArray>\n")
    write(header,"     <DataArray type=\"$(I64)\" Name=\"offsets\" format=\"$(format)\">\n")
    node_counter=0
    for i=1:length(cells_cpu)
        node_counter=node_counter+length(cells_cpu[i].nodes_range)
        write(header,"      $(node_counter)\n")
    end
    write(header,"     </DataArray>\n")
    write(header,"     <DataArray type=\"$(I64)\" Name=\"faces\" format=\"$(format)\">\n")

    # This is needed because boundary faces are missing from cell level connectivity

    # Version 2 (x2.8 faster)
    # Calculating all the faces that belong to each cell
    all_cell_faces = Vector{Int64}[Int64[] for _ ∈ eachindex(cells_cpu)] 
    for fID ∈ eachindex(faces_cpu)
        owners = faces_cpu[fID].ownerCells
        owner1 = owners[1]
        owner2 = owners[2]
        push!(all_cell_faces[owner1],fID)
        if owner1 !== owner2 #avoid duplication of cells for boundary faces
            push!(all_cell_faces[owner2],fID)
        end
    end

    for (cID, fIDs) ∈ enumerate(all_cell_faces)
        write(header,"\t$(length(all_cell_faces[cID]))\n") # No. of Faces for each cell
        for fID ∈ fIDs
            # VTK wants face nodes anticlockwise seen from outside the cell. Stored face nodes
            # point out of the owner cell, so the neighbour takes them in reverse
            nIDs=face_nodes_cpu[faces_cpu[fID].nodes_range] # Get ids of nodes of face
            if faces_cpu[fID].ownerCells[1] != cID
                nIDs=reverse(nIDs)
            end
            write(
                header,"\t$(length(faces_cpu[fID].nodes_range)) $(join(nIDs .- 1," "))\n"
                )
        end
    end

    write(header,"     </DataArray>\n")
    write(header,"     <DataArray type=\"$(I64)\" Name=\"faceoffsets\" format=\"$(format)\">\n")

    for fIDs ∈ all_cell_faces
        totalNodes = 0
        for fID ∈ fIDs
            node_count = length(faces_cpu[fID].nodes_range)
            totalNodes += node_count
        end
        x += 1 + length(fIDs) + totalNodes
        write(header,"     $(x)\n")
    end

    write(header,"     </DataArray>\n")
    write(header,"     <DataArray type=\"$(I64)\" Name=\"types\" format=\"$(format)\">\n")

    for i=1:length(cells_cpu)
        write(header,"      $(poly)\n")
    end
    write(header,"     </DataArray>\n")
    write(header,"    </Cells>\n")
    write(header,"    <CellData>\n")

    # Write footer information

    footer = IOBuffer()
    write(footer,"   </Piece>\n")
    write(footer,"  </UnstructuredGrid>\n")
    write(footer," </VTKFile>\n")

    return VTKWriter3D(
        String(take!(header)), 
        String(take!(footer)),
        Collection(".vtu")
        )
end


function write_results(
    iteration::TI, time, mesh, meshData::VTKWriter3D, BCs, args...; suffix="") where TI
    filename = _vtk_name(iteration, time)*suffix*".vtu"
    cells, points = by_location(args)
    open(filename,"w") do io
        write(io, meshData.header)
        foreach(((label, field),) -> _xml_ascii_array(io, label, field), cells)
        write(io, "    </CellData>\n")
        if !isempty(points)
            write(io, "    <PointData>\n")
            foreach(((label, field),) -> _xml_ascii_array(io, label, field), points)
            write(io, "    </PointData>\n")
        end
        write(io, meshData.footer)
    end
    nothing
end

function _xml_ascii_array(io, label, field::WrittenScalar)
    write(io,"     <DataArray type=\"Float32\" Name=\"$(label)\" format=\"ascii\">\n")
    foreach(v -> println(io, v), adapt(Array, field.values))
    write(io,"     </DataArray>\n")
end
function _xml_ascii_array(io, label, field::WrittenVector)
    write(io,"     <DataArray type=\"Float32\" Name=\"$(label)\" format=\"ascii\" NumberOfComponents=\"3\">\n")
    x, y, z = (adapt(Array, c.values) for c ∈ (field.x, field.y, field.z))
    foreach(i -> println(io, x[i]," ",y[i] ," ",z[i]), eachindex(x))
    write(io,"     </DataArray>\n")
end
function _xml_ascii_array(io, label, field::AbstractTensorField)
    write(io,"     <DataArray type=\"Float32\" Name=\"$(label)\" format=\"ascii\" NumberOfComponents=\"9\">\n")
    xx, xy, xz, yx, yy, yz, zx, zy, zz = (adapt(Array, getproperty(field, c).values) for c ∈ (:xx, :xy, :xz, :yx, :yy, :yz, :zx, :zy, :zz))
    for i ∈ eachindex(xx)
        println(io, xx[i], " ", xy[i], " ", xz[i])
        println(io, yx[i], " ", yy[i], " ", yz[i])
        println(io, zx[i], " ", zy[i], " ", zz[i])
    end
    write(io,"     </DataArray>\n")
end
_xml_ascii_array(io, label, field) = throw("""
    Input data should be a ScalarField, VectorField or TensorField e.g. ("U", U)
    """)

export write_results
export copy_to_cpu

initialise_writer(format::VTK, mesh::Mesh2, region="") =
    format.binary || !isempty(region) ? VTKBinaryWriter(mesh; region) : VTKWriter2D(nothing, nothing, Collection(".vtk"))

function write_results(
    iteration::TI, time, mesh, meshData::VTKWriter2D, BCs, args...; suffix="") where TI
    filename = _vtk_name(iteration, time)*suffix*".vtk"


    (; cell_nodes) = mesh
    open(filename, "w") do io
        write(io, "# vtk DataFile Version 3.0\n")
        write(io, "XCALibre.jl simulation data\n")
        write(io, "ASCII\n")
        write(io, "DATASET UNSTRUCTURED_GRID\n")
        nPoints = length(mesh.nodes)
        nCells = length(mesh.cells)
        write(io, "POINTS $(nPoints) double\n")

        backend = _get_backend(mesh)
        nodes_cpu, cells_cpu, cell_nodes_cpu = copy_to_cpu(mesh.nodes, mesh.cells, mesh.cell_nodes, backend)

        for node ∈ nodes_cpu
            (; coords) = node
            println(io, coords[1]," ", coords[2]," ", coords[3])
        end
        sumIndeces = 0
        for cell ∈ cells_cpu
            # sumIndeces += length(cell.nodesID)
            sumIndeces += length(cell.nodes_range)
        end
        cellListSize = sumIndeces + nCells
        write(io, "CELLS $(nCells) $(cellListSize)\n")
        for cell ∈ cells_cpu
            # nNodes = length(cell.nodesID)
            nNodes = length(cell.nodes_range)
            nodes = ""
            # for nodeID ∈ cell.nodesID 
            for ni ∈ cell.nodes_range 
                nodeID = cell_nodes_cpu[ni]
                node = "$(nodeID-1)"
                nodes = nodes*" "*node
            end 
            println(io, nNodes," ", nodes)
        end

        write(io, "CELL_TYPES $(nCells)\n")

        for cell ∈ cells_cpu
            # nCellIDs = length(cell.nodesID)
            nCellIDs = length(cell.nodes_range)
            if nCellIDs == 3
                type = "5"
            elseif nCellIDs == 4
                type = "9"
            elseif nCellIDs > 4
                type = "7"
            end
            println(io, type)
        end

        cells, points = by_location(args)
        write(io, "CELL_DATA $(nCells)\n")
        foreach(((label, field),) -> _legacy_array(io, label, field), cells)
        isempty(points) || write(io, "POINT_DATA $(nPoints)\n")
        foreach(((label, field),) -> _legacy_array(io, label, field), points)
    end
end

function _legacy_array(io, label, field::WrittenScalar)
    write(io, "SCALARS $(label) double 1\n")
    write(io, "LOOKUP_TABLE CellColors\n")
    foreach(v -> println(io, v), adapt(Array, field.values))
end
function _legacy_array(io, label, field::WrittenVector)
    write(io, "VECTORS $(label) double\n")
    x, y, z = (adapt(Array, c.values) for c ∈ (field.x, field.y, field.z))
    foreach(i -> println(io, x[i]," ",y[i] ," ",z[i]), eachindex(x))
end
function _legacy_array(io, label, field::AbstractTensorField)
    write(io, "TENSORS $(label) double\n")
    xx, xy, xz, yx, yy, yz, zx, zy, zz = (adapt(Array, getproperty(field, c).values) for c ∈ (:xx, :xy, :xz, :yx, :yy, :yz, :zx, :zy, :zz))
    for i ∈ eachindex(xx)
        println(io, xx[i], " ", xy[i], " ", xz[i])
        println(io, yx[i], " ", yy[i], " ", yz[i])
        println(io, zx[i], " ", zy[i], " ", zz[i])
    end
end
_legacy_array(io, label, field) = throw("""
    Input data should be a ScalarField, VectorField or TensorField e.g. ("U", U)
    """)

copy_scalarfield_to_cpu(a, backend::KernelAbstractions.GPU) = adapt(Array, a)

function copy_scalarfield_to_cpu(a, backend::KernelAbstractions.CPU)
    a_cpu = a
    return a_cpu
end

copy_to_cpu(a, b, c, backend::KernelAbstractions.GPU) = adapt(Array, a), adapt(Array, b), adapt(Array, c)

function copy_to_cpu(a, b, c, backend::KernelAbstractions.CPU)
    a_cpu = a
    b_cpu = b
    c_cpu = c
    return a_cpu, b_cpu, c_cpu
end
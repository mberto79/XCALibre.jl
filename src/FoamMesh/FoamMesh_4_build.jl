export FOAM3D_mesh

"""
    FOAM3D_mesh(mesh_file; scale=1, unit=nothing, integer_type=Int32, float_type=Float64)

Read and convert 3D OpenFOAM mesh file into XCALibre.jl. Note that, at present, it is not recommended to run 2D cases using meshes imported using this function.

`cellZones` are read as cell groups ([`cellgroups`](@ref)) and the interior faces of `faceZones` as face groups ([`facegroups`](@ref)); a cell or a face is in one zone at most.

### Input

- `mesh_file` -- path to mesh file.

### Optional arguments

- `scale` -- used to scale mesh file e.g. scale=0.001 will convert mesh from mm to metres defaults to 1 i.e. no scaling

- `unit` -- the length unit of the file, e.g. `unit=u"mm"` (with `using Unitful`), in place of `scale`

- `integer_type` - integer type of the mesh indices; `Int64` is needed only when a mesh has more than 2^31 faces, face-node entries or matrix entries, and reading such a mesh as `Int32` stops with an error saying so

- `float_type` - select interger type to use in the mesh (Float32 may be useful on GPU runs) 

"""
function FOAM3D_mesh(mesh_file; scale=1, unit=nothing, integer_type=Int32, float_type=Float64)
    mesh = polymesh(mesh_file, length_scale(unit, scale), integer_type)
    name_interior_faces!(mesh, read_facezones(mesh_file, mesh))
    return Mesh.convert_mesh_float(mesh, float_type)
end

# the mesh of a polyMesh directory with its cell zones as cell groups
function polymesh(mesh_file, scale, integer_type)
    mesh = _with_index_capacity(integer_type) do
        foamdata = read_FOAM3D(mesh_file, scale, integer_type, Float64)
        connectivity = connect_mesh(foamdata, integer_type, Float64)
        generate_mesh(foamdata, connectivity, integer_type, Float64)
    end
    Mesh.compute_geometry!(mesh) # OpenFOAM defines the face orientation
    foreach(((name, cells),) -> Mesh.add_cellgroup!(mesh, name, cells), read_zones(joinpath(mesh_file, "cellZones"), "cellLabels"))
    mesh
end

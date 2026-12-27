export generate!

"""
    generate!(builder::MeshBuilder2D; integer_type=Int32, float_type=Float64)

The mesh of the blocks of `builder`, as `UNV2D_mesh` gives one from a file.
"""
function generate!(builder::MeshBuilder2D; integer_type=Int32, float_type=Float64)
    stats = @timed update_mesh_format(generate_mesh!(builder), integer_type, float_type)
    mesh = stats.value
    println("Mesh information")
    println("")
    println("Number of cells: ", length(mesh.cells))
    println("Number of faces: ", length(mesh.faces))
    println("Number of nodes: ", length(mesh.nodes))
    println("Number of boundaries: ", length(mesh.boundaries))
    println("")
    println("Mesh built in ", stats.time," seconds (allocated ", stats.bytes," bytes)")
    mesh
end

function generate_mesh!(builder::MeshBuilder2D{I,F}) where {I,F}
    mesh = build!(builder)
    connect!(mesh, builder)
    mesh
end
# The geometry of a mesh, checked on a box of 1 m of 5×5×5 cells
using XCALibre
using LinearAlgebra

grids_dir = pkgdir(XCALibre, "examples/0_GRIDS")
grid = "3d_box_1000x1000x1000mm_5.unv"

mesh_file = joinpath(grids_dir, grid)
mesh = UNV3D_mesh(mesh_file, scale=0.001)

cells, faces = mesh.cells, mesh.faces
edge_length = 1/5

println("cell volume  ", extrema(cell.volume for cell ∈ cells), ", exact ", edge_length^3)
println("face area    ", extrema(face.area for face ∈ faces), ", exact ", edge_length^2)
println("patch areas  ", [sum(faces[fID].area for fID ∈ boundary.IDs_range) for boundary ∈ mesh.boundaries], ", exact 1")
println("box volume   ", sum(cell.volume for cell ∈ cells), ", exact 1")
println("|normal|     ", extrema(norm(face.normal) for face ∈ faces), ", exact 1")

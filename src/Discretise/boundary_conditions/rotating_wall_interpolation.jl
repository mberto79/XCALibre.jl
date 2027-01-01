
@inline function boundary_interpolation!(
    BC::RotatingWall, psif::FaceVectorField, psi, faces, cells, boundary_cellsID, time, fID)
    @inbounds psif[fID] = BC.value(faces[fID])
    nothing
end
# Catch all interpolation for Periodic
@inline boundary_interpolation!(BC::Periodic, phif, phi, faces, cells, boundary_cellsID, time, fID) = 
begin
    nothing 
end

# a pair takes the linear value of the interior face it stands for, on both faces
@inline function boundary_interpolation!(BC::PeriodicParent, phif, phi, faces, cells, boundary_cellsID, time, fID)
    @inbounds begin
        pfID = BC.value.face_map[fID - patch_faces(BC).start + 1]
        cID, pcID = faces.ownerCells[fID][1], faces.ownerCells[pfID][1]
        face = ConnectionFace(faces, cells, fID, cID, pcID, BC.value.transform)
        phif[fID] = phif[pfID] = face_value(Linear(), face, nothing, CellPair(phi, nothing, cID, pcID))
    end
    nothing
end

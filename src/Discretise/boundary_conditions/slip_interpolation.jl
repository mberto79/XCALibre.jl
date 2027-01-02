@inline function boundary_interpolation!(
    BC::Slip, phif::FaceScalarField, phi, faces, cells, boundary_cellsID, time, fID)
    @inbounds begin
        cID = boundary_cellsID[fID]
        phif[fID] = phi[cID] 
    end
    nothing
end

@inline function boundary_interpolation!(
    BC::Slip, psif::FaceVectorField, psi, faces, cells, boundary_cellsID, time, fID)
    @inbounds begin
        cID = boundary_cellsID[fID]
        normal = faces.normal[fID]

        psi_cell = psi[cID]
        psi_normal = (psi_cell⋅normal)*normal

        psif[fID] = psi_cell - psi_normal
    end
    nothing
end
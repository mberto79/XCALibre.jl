@inline function boundary_interpolation!(
    BC::Symmetry, phif::FaceScalarField, phi, faces, cells, boundary_cellsID, time, fID)
    @inbounds begin
        cID = boundary_cellsID[fID]
        phif[fID] = phi[cID]
    end
    nothing
end

@inline function boundary_interpolation!(
    BC::Symmetry, psif::FaceVectorField, psi, faces, cells, boundary_cellsID, time, fID)
    @inbounds begin
        cID = boundary_cellsID[fID]
        normal = faces.normal[fID]
        psi_cell = psi[cID]
        psif[fID] = psi_cell - (psi_cell⋅normal)*normal
    end
    nothing
end

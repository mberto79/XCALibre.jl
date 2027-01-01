@inline function boundary_interpolation!(
    BC::Robin, phif::FaceScalarField, phi, faces, cells, boundary_cellsID, time, fID)
    @inbounds begin
        delta = faces.delta[fID]
        cID = boundary_cellsID[fID]
        (; a, b, value) = BC.value
        phif[fID] = (value*delta + b*phi[cID]) / (a*delta + b)
    end
    nothing
end

@inline function boundary_interpolation!(
    BC::Robin, psif::FaceVectorField, psi, faces, cells, boundary_cellsID, time, fID)
    @inbounds begin
        error("Robin boundary condition for vector fields is not implemented yet.")
    end
    nothing
end

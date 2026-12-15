@inline function boundary_interpolation!(
    BC::Empty, phif::FaceScalarField, phi, faces, cells, boundary_cellsID, time, fID)
    @inbounds begin
        phif[fID] = 0.0 
    end
    nothing
end


@inline function boundary_interpolation!(
    BC::Empty, psif::FaceVectorField, psi, faces, cells, boundary_cellsID, time, fID)
    @inbounds begin
        psif[fID] = SVector{3}(0.0,0.0,0.0)
    end
    nothing
end

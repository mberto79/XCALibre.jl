# face value φ_f = φ_P + g δ with the gradient g evaluated at the face centre and `time`
@inline function boundary_interpolation!(
    BC::NeumannFunction, phif::FaceScalarField, phi, boundary_cellsID, time, fID)
    (; faces) = phi.mesh
    @inbounds begin
        i = fID - BC.IDs_range.start + 1
        cID = boundary_cellsID[fID]
        phif[fID] = phi[cID] + faces.delta[fID]*_neumann_gradient(BC, faces, fID, time, i)
    end
    nothing
end

@inline function boundary_interpolation!(
    BC::NeumannFunction, psif::FaceVectorField, psi, boundary_cellsID, time, fID)
    (; faces) = psi.mesh
    @inbounds begin
        i = fID - BC.IDs_range.start + 1
        cID = boundary_cellsID[fID]
        psif[fID] = psi[cID] + faces.delta[fID]*_neumann_gradient(BC, faces, fID, time, i)
    end
    nothing
end

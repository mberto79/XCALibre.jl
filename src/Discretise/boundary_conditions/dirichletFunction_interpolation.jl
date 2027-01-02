# Face interpolation overwrites boundary faces with the owner-cell value, so the prescribed
# value is written on every call, for plain functions and `XCALibreUserFunctor`s alike
@inline function boundary_interpolation!(
    BC::DirichletFunction, phif::FaceScalarField, phi, faces, cells, boundary_cellsID, time, fID)
    @inbounds begin
        i = fID - BC.IDs_range.start + 1
        phif[fID] = BC.value(faces.centre[fID], time, i)
    end
    nothing
end

@inline function boundary_interpolation!(
    BC::DirichletFunction, psif::FaceVectorField, psi, faces, cells, boundary_cellsID, time, fID)
    @inbounds begin
        i = fID - BC.IDs_range.start + 1
        psif[fID] = BC.value(faces.centre[fID], time, i)
    end
    nothing
end

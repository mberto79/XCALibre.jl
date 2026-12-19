export surface_gradient!

function surface_gradient!(mesh, gradf, phif, phi, BCs, time, config)
    interpolate!(mesh, phif, phi)
    correct_boundaries!(mesh, phif, phi, BCs, time, config)
    n_bfaces = length(mesh.boundary_cellsID)
    launch!(_surface_gradient!, length(mesh.faces), gradf, phif, phi, mesh.faces, mesh.boundary_cellsID, n_bfaces)
end

@kernel function _surface_gradient!(gradf, phif, phi, faces, boundary_cellsID, n_bfaces)
    fID = @index(Global)

    @uniform begin
        gx, gy, gz = gradf.x, gradf.y, gradf.z
    end

    @inbounds begin
        ownerCells, normal, delta = faces.ownerCells[fID], faces.normal[fID], faces.delta[fID]
        snGrad = if fID <= n_bfaces
            (phif[fID] - phi[boundary_cellsID[fID]]) / delta
        else
            (phi[ownerCells[2]] - phi[ownerCells[1]]) / delta
        end

        gx[fID] = snGrad * normal[1]
        gy[fID] = snGrad * normal[2]
        gz[fID] = snGrad * normal[3]
    end
end

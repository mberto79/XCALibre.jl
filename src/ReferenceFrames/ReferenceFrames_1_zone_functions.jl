export radial_mask!

radial_mask!(x0, radius_inner, radius_outer, hardware, mesh; ID = 1, mask=nothing) = begin
    cells = mesh.cells

    if isnothing(mask)
        mask = ScalarField(mesh)
    end

    # mask first: launch! takes the backend from the first array argument, and x0 may be an SVector
    launch!(_radial_mask!, length(cells), mask, x0, radius_inner, radius_outer, cells, ID)
    return mask
end

@kernel function _radial_mask!(mask, x0, radius_inner, radius_outer, cells, ID)
    cID = @index(Global)

    r = cells[cID].centre - x0
    length = norm(r)

    if length <= radius_outer
        if length >= radius_inner
            mask[cID] = ID
        end
    end
end

disc_mask!(x0, x1, radius_inner, radius_outer, hardware, mesh; ID = 1, mask=nothing) = begin
    cells = mesh.cells

    if isnothing(mask)
        mask = ScalarField(mesh)
    end

    launch!(_disc_mask!, length(cells), mask, x0, x1, radius_inner, radius_outer, cells, ID)
    return mask
end

@kernel function _disc_mask!(mask, x0, x1, radius_inner, radius_outer, cells, ID)
    cID = @index(Global)

    r = cells[cID].centre - x0
    S = x1 - x0

    dot_rS = r ⋅ S
    dot_SS = S ⋅ S
    d_squared = (r ⋅ r) - (dot_Rs^2 / dot_SS)

    if dot_rS < 0 && dot_SS < dot_rS
        if d_squared < radius_outer && d_squared > radius_inner
            mask[cID] = ID
        end
    end
end
# the zone mask again from the frame definitions, after the mesh geometry changed
function zone_masks!(rf::RotatingFrames3D, mesh, hardware)
    fill!(rf.global_mask.values, 0)
    for (ID, z) ∈ enumerate(rf.zones)
        disc_mask!(z.x0, z.x1, z.radius_inner, z.radius_outer, hardware, mesh; ID, mask=rf.global_mask)
    end
end

function zone_masks!(rf::RotatingFrames2D, mesh, hardware)
    fill!(rf.global_mask.values, 0)
    for (ID, z) ∈ enumerate(rf.zones)
        radial_mask!(z.x0, z.radius_inner, z.radius_outer, hardware, mesh; ID, mask=rf.global_mask)
    end
end

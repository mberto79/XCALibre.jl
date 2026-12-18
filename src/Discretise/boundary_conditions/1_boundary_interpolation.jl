export correct_boundaries!

function correct_boundaries!(phif, phi, BCs, time, config)
    (; faces, cells, boundary_cellsID) = phif.mesh
    launch!(_correct_boundaries!, length(boundary_cellsID), BCs, phif, phi, faces, cells, boundary_cellsID, time)
end

@kernel function _correct_boundaries!(BCs, phif, phi, faces, cells, boundary_cellsID, time)
    fID = @index(Global)
    @inbounds adjust_boundaries!(BCs, phif, phi, faces, cells, boundary_cellsID, time, fID)
end

@generated function adjust_boundaries!(
    BCs, phif, phi, faces, cells, boundary_cellsID, time, fID)
    unpacked_BCs = []
    for bci ∈ 1:length(BCs.parameters)
        unpack = quote
            BC = BCs[$bci]
            (; start, stop) = patch_faces(BC)
                if start <= fID <= stop
                    boundary_interpolation!(
                        BC, phif, phi, faces, cells, boundary_cellsID, time, fID)
                end
        end
        push!(unpacked_BCs, unpack)
    end
    quote
        $(unpacked_BCs...)
        nothing 
    end
end
export correct_boundaries!, cell_values!

# face values of every patch and pair
function correct_boundaries!(mesh, phif, phi, BCs, time)
    (; faces, cells, boundary_cellsID, connections) = mesh
    launch!(_correct_boundaries!, length(boundary_cellsID), shared(BCs), connections, phif, phi, faces, cells,
        boundary_cellsID, time)
    patch_face_values!(mesh, phif, phi, dependent(BCs), time)
end

"""
    cell_values!(φf::FaceView)
    cell_values!(mesh, φ, bcs, time)

Sets `φ` in the cells of the conditions that fix it there (`cell_value`), averaged over their faces, then its ghost cells.
A model calls it for a field it computes, such as an eddy viscosity, before the face values.
"""
cell_values!(mesh, φ, bcs, time) = cell_average!(φ.values, ValueHook(), bcs, mesh, time) && exchange!(mesh, φ)

@kernel function _correct_boundaries!(BCs, connections, phif, phi, faces, cells, boundary_cellsID, time)
    fID = @index(Global)
    @inbounds if is_paired(connections.pair, fID)
        pair_value!(phif, phi, pair_side(connections, faces, cells, boundary_cellsID, fID))
    else
        adjust_boundaries!(BCs, phif, phi, faces, boundary_cellsID, time, fID)
    end
end

@inline adjust_boundaries!(::Tuple{}, args...) = nothing
@inline function adjust_boundaries!(BCs::Tuple, phif, phi, faces, boundary_cellsID, time, fID)
    BC = first(BCs)
    (; start, stop) = patch_faces(BC)
    start <= fID <= stop && return boundary_interpolation!(BC, phif, phi, faces, boundary_cellsID, time, fID)
    adjust_boundaries!(Base.tail(BCs), phif, phi, faces, boundary_cellsID, time, fID)
end

# face values of the patches of `BCs` alone, each in a launch of its own
patch_face_values!(mesh, phif, phi, ::Tuple{}, time) = nothing
function patch_face_values!(mesh, phif, phi, BCs::Tuple, time)
    BC = first(BCs)
    r = patch_faces(BC)
    isempty(r) || launch!(_patch_face_values!, length(r), BC, phif, phi, mesh.faces, mesh.boundary_cellsID, time, first(r))
    patch_face_values!(mesh, phif, phi, Base.tail(BCs), time)
end

@kernel function _patch_face_values!(BC, phif, phi, faces, boundary_cellsID, time, start)
    i = @index(Global)
    @inbounds boundary_interpolation!(BC, phif, phi, faces, boundary_cellsID, time, i + start - 1)
end

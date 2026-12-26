export correct_boundaries!, cell_values!

# face values of every patch and pair
function correct_boundaries!(mesh, phif, phi, BCs, time)
    (; faces, cells, boundary_cellsID, connections) = mesh
    launch!(_correct_boundaries!, length(boundary_cellsID), shared(BCs), connections, phif, phi, faces, cells,
        boundary_cellsID, time)
    _dependent_faces!(dependent(BCs), phif, phi, faces, boundary_cellsID, time)
end

"""
    cell_values!(φf::FaceView)
    cell_values!(mesh, φ, bcs)

Sets `φ` in the cells of the conditions that fix it there (`cell_value`), averaged over their faces, then its ghost cells.
A model calls it for a field it computes, such as an eddy viscosity, before the face values.
"""
cell_values!(mesh, φ, bcs) = cell_average!(φ.values, ValueHook(), bcs, mesh) && exchange!(mesh, φ)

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

# a BC with data in a launch of its own over its faces
_dependent_faces!(::Tuple{}, args...) = nothing
function _dependent_faces!(BCs::Tuple, phif, phi, faces, boundary_cellsID, time)
    BC = first(BCs)
    r = patch_faces(BC)
    isempty(r) || launch!(_patch_face_values!, length(r), BC, phif, phi, faces, boundary_cellsID, time, first(r))
    _dependent_faces!(Base.tail(BCs), phif, phi, faces, boundary_cellsID, time)
end

@kernel function _patch_face_values!(BC, phif, phi, faces, boundary_cellsID, time, start)
    i = @index(Global)
    @inbounds boundary_interpolation!(BC, phif, phi, faces, boundary_cellsID, time, i + start - 1)
end

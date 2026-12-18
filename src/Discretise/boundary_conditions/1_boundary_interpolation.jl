export correct_boundaries!

# face values of every patch, then the cell values BCs set in their cells (averaged over a cell's faces)
function correct_boundaries!(phif, phi, BCs, time, config)
    mesh = phif.mesh
    (; faces, cells, boundary_cellsID) = mesh
    launch!(_correct_boundaries!, length(boundary_cellsID), shared(BCs), phif, phi, faces, cells, boundary_cellsID, time)
    _dependent_faces!(dependent(BCs), phif, phi, faces, cells, boundary_cellsID, time)
    _cell_values!(phi, BCs, mesh)
end

_cell_values!(phi::AbstractScalarField, BCs::Tuple, mesh) = cell_average!(phi.values, ValueHook(), BCs, mesh) && exchange!(phi)
_cell_values!(phi, BCs, mesh) = nothing

@kernel function _correct_boundaries!(BCs, phif, phi, faces, cells, boundary_cellsID, time)
    fID = @index(Global)
    @inbounds adjust_boundaries!(BCs, phif, phi, faces, cells, boundary_cellsID, time, fID)
end

@inline adjust_boundaries!(::Tuple{}, args...) = nothing
@inline function adjust_boundaries!(BCs::Tuple, phif, phi, faces, cells, boundary_cellsID, time, fID)
    BC = first(BCs)
    (; start, stop) = patch_faces(BC)
    start <= fID <= stop && return boundary_interpolation!(BC, phif, phi, faces, cells, boundary_cellsID, time, fID)
    adjust_boundaries!(Base.tail(BCs), phif, phi, faces, cells, boundary_cellsID, time, fID)
end

# a BC with data in a launch of its own over its faces
_dependent_faces!(::Tuple{}, args...) = nothing
function _dependent_faces!(BCs::Tuple, phif, phi, faces, cells, boundary_cellsID, time)
    BC = first(BCs)
    r = patch_faces(BC)
    isempty(r) || launch!(_dependent_faces_kernel!, length(r), BC, phif, phi, faces, cells, boundary_cellsID, time, first(r))
    _dependent_faces!(Base.tail(BCs), phif, phi, faces, cells, boundary_cellsID, time)
end

@kernel function _dependent_faces_kernel!(BC, phif, phi, faces, cells, boundary_cellsID, time, start)
    i = @index(Global)
    @inbounds boundary_interpolation!(BC, phif, phi, faces, cells, boundary_cellsID, time, i + start - 1)
end

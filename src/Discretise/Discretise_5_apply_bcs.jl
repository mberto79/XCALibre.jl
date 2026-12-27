export apply_boundary_conditions!

function apply_boundary_conditions!(mesh, eqn, BCs, component, time)
    model = eqn.model

    A = _A(eqn)
    b = _b(eqn, component)

    # Deconstruct mesh to required fields
    (; faces, cells, boundary_cellsID, boundary_cells, boundary_cell_faces_range, boundary_cell_faces) = mesh

    # Call sparse array field accessors
    colval = _colval(A)
    rowptr = _rowptr(A)
    nzval = _nzval(A)
    diag_nz = eqn.equation.diag_nz

    # one work item per boundary cell adds its faces in face order: each matrix row and source entry
    # is written by one work item only, so the assembly does not depend on the thread count
    launch!(_cell_rows!, length(boundary_cells),
        shared(BCs), mesh.connections, model.terms, faces, cells, mesh.face_gDiff, boundary_cellsID,
        boundary_cell_faces_range, boundary_cell_faces, colval, rowptr, nzval, diag_nz, b, component, time,
        turned_pairs(eqn.equation))
    _dependent_rows!(dependent(BCs), model.terms, faces, boundary_cellsID, nzval, diag_nz, b, component, time)
end

# a BC with data in a launch of its own, one work item per cell of its patch
_dependent_rows!(::Tuple{}, args...) = nothing
function _dependent_rows!(BCs::Tuple, args::Vararg{Any,N}) where N
    BC = first(BCs)
    n = length(patch_cell_table(BC).cells)
    n == 0 || launch!(_patch_cell_rows!, n, BC, args...)
    _dependent_rows!(Base.tail(BCs), args...)
end

@kernel function _patch_cell_rows!(BC, terms, faces, boundary_cellsID, nzval, diag_nz, b, component, time)
    j = @index(Global)
    table = patch_cell_table(BC)
    @inbounds for k ∈ table.ranges[j]
        _face_rows!(BC, terms, faces, boundary_cellsID, nzval, diag_nz, b, component, time, table.faces[k],
            first(patch_faces(BC)))
    end
end

@kernel function _cell_rows!(
    BCs, connections, terms, faces, cells, face_gDiff, boundary_cellsID,
    boundary_cell_faces_range, boundary_cell_faces, colval, rowptr, nzval, diag_nz, b, component, time, turned)
    j = @index(Global)
    @inbounds for k ∈ boundary_cell_faces_range[j]
        fID = boundary_cell_faces[k]
        if is_paired(connections.pair, fID)
            cellID = boundary_cellsID[fID]
            s = pair_side(connections, faces, cells, boundary_cellsID, fID)
            AP, BP = pair_row!(terms, s, face_gDiff, (; nzval, rowptr, colval, cellID, turned, component))
            nzval[diag_nz[cellID]] += AP
            b[cellID] += BP
        else
            _patch_rows!(BCs, terms, faces, boundary_cellsID, nzval, diag_nz, b, component, time, fID)
        end
    end
end

# the patch of face fID, found by recursion over the conditions; its terms are summed, then written to the row
@inline _patch_rows!(::Tuple{}, args...) = nothing
@inline function _patch_rows!(BCs::Tuple, terms, faces, boundary_cellsID, nzval, diag_nz, b, component, time, fID)
    BC = first(BCs)
    (; start, stop) = patch_faces(BC)
    start <= fID <= stop &&
        return _face_rows!(BC, terms, faces, boundary_cellsID, nzval, diag_nz, b, component, time, fID, start)
    _patch_rows!(Base.tail(BCs), terms, faces, boundary_cellsID, nzval, diag_nz, b, component, time, fID)
end

@inline function _face_rows!(BC, terms, faces, boundary_cellsID, nzval, diag_nz, b, component, time, fID, start)
    @inbounds begin
        cellID = boundary_cellsID[fID]
        face = BoundaryFace(faces, fID, cellID, fID - start + 1)
        r = boundary_law(BC, face, patch_data(BC), (; time))
        z = zero(eltype(nzval))
        AP, BP = _sum_terms(z, z, BC, r, terms, face, component)
        nzval[diag_nz[cellID]] += AP
        b[cellID] += BP
    end
    nothing
end

@inline _sum_terms(AP, BP, BC, r, ::Tuple{}, face, component) = (AP, BP)
@inline function _sum_terms(AP, BP, BC, r, terms::Tuple, face, component)
    ap, bp = lower(first(terms), BC, r, face, component)
    _sum_terms(AP + oftype(AP, ap), BP + oftype(BP, bp), BC, r, Base.tail(terms), face, component)
end

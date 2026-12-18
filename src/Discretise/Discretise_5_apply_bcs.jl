export apply_boundary_conditions!



apply_boundary_conditions!(eqn, BCs, component, time, config) = begin
    _apply_boundary_conditions!(eqn.model, BCs, eqn, component, time, config)
end

# Apply Boundaries Function
function _apply_boundary_conditions!(
    model::Model{TN,SN,T,S}, BCs::B, eqn, component, time, config) where {TN,SN,T,S,B}
    nTerms = length(model.terms)

    # Retriecve variables for function
    mesh = model.terms[1].phi.mesh
    A = _A(eqn)
    b = _b(eqn, component)

    # Deconstruct mesh to required fields
    (; faces, cells, boundary_cellsID, boundary_cells, boundary_cell_faces_range, boundary_cell_faces) = mesh

    # Call sparse array field accessors
    colval = _colval(A)
    rowptr = _rowptr(A)
    nzval = _nzval(A)
    diag_nz = eqn.equation.diag_nz

    for BC ∈ BCs
        facesID_range = patch_faces(BC)
        # start_ID = facesID_range[1]

        # update user defined boundary storage (if needed)
        update_user_boundary!(BC, faces, cells, facesID_range, time, config)
        
    end

    # one work item per boundary cell adds its faces in face order: each matrix row and source entry
    # is written by one work item only, so the assembly does not depend on the thread count
    launch!(apply_boundary_conditions_kernel!, length(boundary_cells),
        model, shared(BCs), model.terms, faces, cells, boundary_cellsID, boundary_cells,
        boundary_cell_faces_range, boundary_cell_faces, colval, rowptr, nzval, diag_nz, b, component, time)
    _dependent_rows!(dependent(BCs), model.terms, faces, cells, boundary_cellsID, colval, rowptr, nzval, diag_nz, b,
        component, time)
end

# a BC with data in a launch of its own, one work item per cell of its patch
_dependent_rows!(::Tuple{}, args...) = nothing
function _dependent_rows!(BCs::Tuple, terms, faces, cells, boundary_cellsID, colval, rowptr, nzval, diag_nz, b,
    component, time)
    BC = first(BCs)
    n = length(patch_cell_table(BC).cells)
    n == 0 || launch!(_dependent_rows_kernel!, n, BC, terms, faces, cells, boundary_cellsID, colval, rowptr, nzval,
        diag_nz, b, component, time)
    _dependent_rows!(Base.tail(BCs), terms, faces, cells, boundary_cellsID, colval, rowptr, nzval, diag_nz, b,
        component, time)
end

@kernel function _dependent_rows_kernel!(BC, terms, faces, cells, boundary_cellsID, colval, rowptr, nzval, diag_nz, b,
    component, time)
    j = @index(Global)
    table = patch_cell_table(BC)
    @inbounds for k ∈ table.ranges[j]
        _face_rows!(BC, terms, faces, cells, boundary_cellsID, colval, rowptr, nzval, diag_nz, b, component, time,
            table.faces[k], first(patch_faces(BC)))
    end
end

update_user_boundary!(
    BC::AbstractBoundary, faces, cells, facesID_range, time, config) = nothing

@kernel function apply_boundary_conditions_kernel!(
    model, BCs, terms, faces, cells, boundary_cellsID, boundary_cells,
    boundary_cell_faces_range, boundary_cell_faces, colval, rowptr, nzval, diag_nz, b, component, time)
    j = @index(Global)
    @inbounds for k ∈ boundary_cell_faces_range[j]
        _patch_rows!(BCs, terms, faces, cells, boundary_cellsID, colval, rowptr, nzval, diag_nz, b, component,
            time, boundary_cell_faces[k])
    end
end

# the patch of face fID, found by recursion over the conditions; its terms are summed, then written to the row
@inline _patch_rows!(::Tuple{}, args...) = nothing
@inline function _patch_rows!(BCs::Tuple, terms, faces, cells, boundary_cellsID, colval, rowptr, nzval, diag_nz, b,
    component, time, fID)
    BC = first(BCs)
    (; start, stop) = patch_faces(BC)
    if start <= fID <= stop
        _face_rows!(BC, terms, faces, cells, boundary_cellsID, colval, rowptr, nzval, diag_nz, b, component, time,
            fID, start)
        return nothing
    end
    _patch_rows!(Base.tail(BCs), terms, faces, cells, boundary_cellsID, colval, rowptr, nzval, diag_nz, b,
        component, time, fID)
end

@inline function _face_rows!(BC, terms, faces, cells, boundary_cellsID, colval, rowptr, nzval, diag_nz, b, component,
    time, fID, start)
    @inbounds begin
        cellID = boundary_cellsID[fID]
        zcellID = diag_nz[cellID]
        face = BoundaryFace(faces, fID, cellID, fID - start + 1)
        r = boundary_law(BC, face, patch_data(BC), (; time))
        z = zero(eltype(nzval))
        AP, BP = _sum_terms(z, z, BC, r, terms, face, (; colval, rowptr, nzval, zcellID, cells, time), component)
        nzval[zcellID] += AP
        b[cellID] += BP
    end
    nothing
end

@inline _sum_terms(AP, BP, BC, r, ::Tuple{}, face, old, component) = (AP, BP)
@inline function _sum_terms(AP, BP, BC, r, terms::Tuple, face, old, component)
    ap, bp = _term_coefficients(BC, r, first(terms), face, old, component)
    _sum_terms(AP + oftype(AP, ap), BP + oftype(BP, bp), BC, r, Base.tail(terms), face, old, component)
end

# a condition without a law (`nothing`) keeps its functor bodies
@inline _term_coefficients(BC, ::Nothing, term, face, old, component) = BC(term, old.colval, old.rowptr, old.nzval,
    face.cell, old.zcellID, old.cells, getfield(face, :faces), face.index, face.patch_index, component, old.time)
@inline _term_coefficients(BC, r, term, face, old, component) = lower(term, BC, r, face, component)

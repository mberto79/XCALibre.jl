export apply_boundary_conditions!

function apply_boundary_conditions!(mesh, eqn, BCs, time)
    model = eqn.model

    A = _A(eqn)
    b = _b(eqn)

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
        boundary_cell_faces_range, boundary_cell_faces, colval, rowptr, nzval, diag_nz, b, time,
        turned_pairs(eqn.equation))
    _dependent_rows!(dependent(BCs), model.terms, faces, boundary_cellsID, nzval, diag_nz, b, time)
end

# a BC with data in a launch of its own, one work item per cell of its patch
_dependent_rows!(::Tuple{}, args...) = nothing
function _dependent_rows!(BCs::Tuple, args::Vararg{Any,N}) where N
    BC = first(BCs)
    n = length(patch_cell_table(BC).cells)
    n == 0 || launch!(_patch_cell_rows!, n, BC, args...)
    _dependent_rows!(Base.tail(BCs), args...)
end

@kernel function _patch_cell_rows!(BC, terms, faces, boundary_cellsID, nzval, diag_nz, b, time)
    j = @index(Global)
    table = patch_cell_table(BC)
    @inbounds for k ∈ table.ranges[j]
        _face_rows!(BC, terms, faces, boundary_cellsID, nzval, diag_nz, b, time, table.faces[k],
            first(patch_faces(BC)))
    end
end

@kernel function _cell_rows!(
    BCs, connections, terms, faces, cells, face_gDiff, boundary_cellsID,
    boundary_cell_faces_range, boundary_cell_faces, colval, rowptr, nzval, diag_nz, b, time, turned)
    j = @index(Global)
    @inbounds for k ∈ boundary_cell_faces_range[j]
        fID = boundary_cell_faces[k]
        if is_paired(connections.pair, fID)
            cellID = boundary_cellsID[fID]
            s = pair_side(connections, faces, cells, boundary_cellsID, fID)
            AP, BP = pair_row!(terms, s, face_gDiff, (; nzval, rowptr, colval, cellID, turned), zero(eltype(b)))
            nzval[diag_nz[cellID]] += AP
            b[cellID] += BP
        else
            _patch_rows!(BCs, terms, faces, boundary_cellsID, nzval, diag_nz, b, time, fID)
        end
    end
end

# the patch of face fID, found by recursion over the conditions; its terms are summed, then written to the row
@inline _patch_rows!(::Tuple{}, args...) = nothing
@inline function _patch_rows!(BCs::Tuple, terms, faces, boundary_cellsID, nzval, diag_nz, b, time, fID)
    BC = first(BCs)
    (; start, stop) = patch_faces(BC)
    start <= fID <= stop &&
        return _face_rows!(BC, terms, faces, boundary_cellsID, nzval, diag_nz, b, time, fID, start)
    _patch_rows!(Base.tail(BCs), terms, faces, boundary_cellsID, nzval, diag_nz, b, time, fID)
end

@inline function _face_rows!(BC, terms, faces, boundary_cellsID, nzval, diag_nz, b, time, fID, start)
    @inbounds begin
        cellID = boundary_cellsID[fID]
        face = BoundaryFace(faces, fID, cellID, fID - start + 1)
        r = respond(BC, face, time)
        z = zero(eltype(nzval))
        AP, BP = _sum_terms(z, zero(eltype(b)), BC, r, terms, face)
        nzval[diag_nz[cellID]] += AP
        b[cellID] += BP
        _store_corrections!(terms, BC, r, face)
    end
    nothing
end
# the non-orthogonal correction of a pressure equation, kept per face for the flux it gives, as between two cells
@inline _store_corrections!(::Tuple{}, bc, r, face) = nothing
@inline _store_corrections!(terms::Tuple, bc, r, face) = (_store_parts!(first(terms), bc, r, face); _store_corrections!(Base.tail(terms), bc, r, face))
@inline _store_parts!(t, bc, r, face) = nothing
@inline _store_parts!(t::Operator{<:Any,<:Any,<:Any,<:Laplacian}, bc, r, face) = _each(p -> _store_part!(p, t, bc, r, face), something(t.grad, ()))
@inline _store_part!(p, t, bc, r, face) = nothing
@inline _store_part!(::NonOrthogonal{<:Any,Nothing}, t, bc, r, face) = nothing
@inline _store_part!(p::NonOrthogonal, t, bc, r, face) = (@inbounds p.store[face.index] = something(explicit_flux(p, t, bc, r, face), zero(face.area)); nothing)

@inline _sum_terms(AP, BP, BC, r, ::Tuple{}, face) = (AP, BP)
@inline function _sum_terms(AP, BP, BC, r, terms::Tuple, face)
    ap, bp = lower(first(terms), BC, r, face)
    _sum_terms(AP + oftype(AP, ap), BP + _all_components(BP, bp), BC, r, Base.tail(terms), face)
end
@inline _all_components(BP::Number, b) = oftype(BP, b)
@inline _all_components(BP::SVector, b::Number) = zero(BP) .+ oftype(first(BP), b)
@inline _all_components(BP::SVector, b) = convert(typeof(BP), b)

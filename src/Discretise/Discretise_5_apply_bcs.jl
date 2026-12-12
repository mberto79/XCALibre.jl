export apply_boundary_conditions!



apply_boundary_conditions!(eqn, BCs, component, time, config) = begin
    _apply_boundary_conditions!(eqn.model, BCs, eqn, component, time, config)
end

# Apply Boundaries Function
function _apply_boundary_conditions!(
    model::Model{TN,SN,T,S}, BCs::B, eqn, component, time, config) where {TN,SN,T,S,B}
    nTerms = length(model.terms)

    # backend = _get_backend(mesh)
    (; hardware) = config
    (; backend, workgroup) = hardware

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
        facesID_range = BC.IDs_range
        # start_ID = facesID_range[1]

        # update user defined boundary storage (if needed)
        update_user_boundary!(BC, faces, cells, facesID_range, time, config)
        
    end

    # one work item per boundary cell adds its faces in face order: each matrix row and source entry
    # is written by one work item only, so the assembly does not depend on the thread count
    ndrange = length(boundary_cells)
    terms = map(t -> Operator(t.flux, t.phi, t.sign, _kernel_type(t.type), t.grad), model.terms)
    kmodel = Model{TN,SN,typeof(terms),S}(terms, model.sources)
    kernel! = _sized(apply_boundary_conditions_kernel!, backend, workgroup, ndrange)
    kernel!(
        kmodel, BCs, terms, faces, cells, boundary_cellsID, boundary_cells,
        boundary_cell_faces_range, boundary_cell_faces, colval, rowptr, nzval, diag_nz, b, component, time,
        ndrange=ndrange
        )

end

update_user_boundary!(
    BC::AbstractBoundary, faces, cells, facesID_range, time, config) = nothing

# Apply boundary conditions kernel definition
# Experimental implementation 

@kernel function apply_boundary_conditions_kernel!(
    model::Model{TN,SN,T,S}, BCs, terms, faces, cells, boundary_cellsID, boundary_cells,
    boundary_cell_faces_range, boundary_cell_faces, colval, rowptr, nzval, diag_nz, b, component, time
    ) where {TN,SN,T,S}
    j = @index(Global)

    @inbounds for k ∈ boundary_cell_faces_range[j]
        calculate_coefficients(
            BCs, model, terms, faces, cells, boundary_cellsID, colval, rowptr, nzval, diag_nz, b, component,
            time, boundary_cell_faces[k])
    end
end

@generated function calculate_coefficients(
    BCs, model, terms, faces, cells, boundary_cellsID, colval, rowptr, nzval, diag_nz, b, component, time, fID)
    N = length(BCs.parameters)
    unroll = Expr(:block)
    for bci ∈ 1:N
        BC_checks = quote
            @inbounds begin
                BC = BCs[$bci] 
                (; start, stop) = BC.IDs_range
                if start <= fID <= stop
                    i = fID - start + 1
                    cellID = boundary_cellsID[fID]

                    zcellID = diag_nz[cellID]
                    AP, BP = apply!(
                        model, BC, terms, 
                        colval, rowptr, nzval, cellID, zcellID, cells, faces, fID, i, component, time
                        )
                    nzval[zcellID] += AP
                    b[cellID] += BP
                    return nothing
                end
            end
        end
        push!(unroll.args, BC_checks)
    end
    return unroll
end

@generated function get_BC(BCs, index)
    N = length(BCs.parameters)
    exprs = Expr(:block)
    for i ∈ 1:N
        ex = quote
            if index == $i
                @inbounds BC = BCs[$i]
                (; start, stop) = BC.IDs_range
                return BC, start, stop
            end
        end
        push!(exprs.args, ex)
    end
    return exprs
end



# Apply generated function definition
@generated function apply!(
    model::Model{TN,SN,T,S}, BC, terms, colval, rowptr, nzval::AbstractArray{F},
    cellID, zcellID, cells, faces, fID, i, component, time
    ) where {TN,SN,T,S,F}

    # Definition of main assignment loop (one per patch)
    func_calls = Expr[]
    for t ∈ 1:TN 
        call = quote
            ap, bp = BC(
                terms[$t], 
                colval, rowptr, nzval, cellID, zcellID, cells, faces, fID, i, component, time
                )
            AP += F(ap)
            BP += F(bp)
        end
        push!(func_calls, call)
    end
    quote
        z = zero(F)
        AP = z
        BP = z
        $(func_calls...)
        return AP, BP
    end
end

# Boundary indices generated function definition
@generated function boundary_indices(mesh::M, BCs::B) where {M<:AbstractMesh,B}

    # Definition of main boundary indices loop (one per patch)
    unpacked_BCs = []
    for i ∈ 1:length(BCs.parameters)
        unpack = quote
            name = BCs[$i].name
            index = boundary_index(boundaries, name)
            BC_indices = (BC_indices..., index)
        end
        push!(unpacked_BCs, unpack)
    end
    quote
        boundaries = mesh.boundaries
        BC_indices = ()
        $(unpacked_BCs...)
        return BC_indices
    end
end

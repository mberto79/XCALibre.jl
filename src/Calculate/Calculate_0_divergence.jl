export Div
export div!

"""
    Div(flux; mesh, result=ScalarField(mesh))

The divergence of the face field `flux` (a face flux, or face vectors dotted with the face area),
bound to its result: `div!(d)` computes `d.result` = Σ_f flux_f / V (or Σ_f flux_f⋅S_f / V).
`result` may be an existing cell field the caller reads.
"""
struct Div{F,R,M} <: AbstractField
    flux::F
    result::R
    mesh::M
end
Div(flux; mesh, result=ScalarField(mesh)) = Div(flux, result, mesh)
Adapt.adapt_structure(a::KernelView, d::Div) = Adapt.adapt(a, d.result)
Base.broadcastable(d::Div) = d.result
Base.@propagate_inbounds Base.getindex(d::Div, i::Integer) = d.result[i]

"""
    div!(d::Div)

Computes the bound divergence `d` from its face field. There is no halo exchange.
"""
div!(d::Div) = (_div!(d.result, d.flux, d.mesh); nothing)

# Divergence function definition

function _div!(phi::ScalarField, psif::FaceVectorField, mesh)
    (; cells, cell_nsign, cell_faces, faces) = mesh
    (; boundary_cells, boundary_cell_faces_range, boundary_cell_faces) = mesh
    launch!(div_kernel!, length(cells), cells, value_type(mesh), cell_faces, cell_nsign, faces, phi, psif)
    launch!(div_boundary_faces_contribution_kernel!, length(boundary_cells),
        faces, cells, phi, psif, boundary_cells, boundary_cell_faces_range, boundary_cell_faces)
end

# Divergence calculation kernel

@kernel inbounds=true function div_kernel!(cells::AbstractArray{Cell{TF,SV,UR}}, F, cell_faces, cell_nsign, faces, phi, psif) where {TF,SV,UR}
    i = @index(Global)
    
    @inbounds begin
        # Extract required fields from cells structure
        volume, faces_range = cells.volume[i], cells.faces_range[i]
        
        # Set work item scalar field value as zero
        # phi.values[i] = 0.0 #zero(TF)
        reduction = zero(TF)
        # Loop over faces to iterate work item scalar field value 
        for fi ∈ faces_range
            # Extract face ID and corresponding normal direction
            fID = cell_faces[fi]
            nsign = cell_nsign[fi]

            # Extract required fields from faces structure
            area, normal = faces.area[fID], faces.normal[fID]

            # Scalar field values calculation
            Sf = area*normal
            # Atomix.@atomic phi.values[i] += psif[fID]⋅Sf*nsign/volume
            reduction += psif[fID]⋅Sf*nsign
        end
        phi.values[i] = reduction/volume # divide only once
    end
end

# Boundary faces contribution kernel

# each boundary cell adds its boundary faces in face order (no atomics: deterministic)
@kernel function div_boundary_faces_contribution_kernel!(
    faces, cells, phi, psif, boundary_cells, boundary_cell_faces_range, boundary_cell_faces)
    j = @index(Global)
    
    @inbounds begin
        cID = boundary_cells[j]
        volume = cells.volume[cID]
        for k ∈ boundary_cell_faces_range[j]
            i = boundary_cell_faces[k]
            area, normal = faces.area[i], faces.normal[i]

            # Boundary contribution calculation (boundary normals are correct by definition)
            Sf = area*normal
            phi.values[cID] += psif[i]⋅Sf/volume
        end
    end
end

# Divergence function definition - FaceScalarField

function _div!(phi::ScalarField, psif::FaceScalarField, mesh)
    (; cells, cell_nsign, cell_faces, faces) = mesh
    (; boundary_cells, boundary_cell_faces_range, boundary_cell_faces) = mesh
    launch!(div_noS_kernel!, length(cells), cells, value_type(mesh), cell_faces, cell_nsign, faces, phi, psif)
    launch!(div_noS_boundary_faces_contribution_kernel!, length(boundary_cells),
        faces, cells, phi, psif, boundary_cells, boundary_cell_faces_range, boundary_cell_faces)
end

# Divergence calculation kernel - FaceScalarField

@kernel function div_noS_kernel!(cells::AbstractArray{Cell{TF,SV,UR}}, F, cell_faces, cell_nsign, faces, phi, psif) where {TF,SV,UR}
    i = @index(Global)
    
    @inbounds begin
        # Extract required fields from cells structure
        volume, faces_range = cells.volume[i], cells.faces_range[i]
        
        # Set work item scalar field value as zero
        # phi.values[i] = 0.0 #zero(TF)
        reduction = zero(TF)
        # Loop over faces to iterate work item scalar field value 
        for fi ∈ faces_range
            # Extract face ID and corresponding normal direction
            fID = cell_faces[fi]
            nsign = cell_nsign[fi]

            # Extract required fields from faces structure
            area, normal = faces.area[fID], faces.normal[fID]

            # Atomix.@atomic phi.values[i] += psif[fID]⋅Sf*nsign/volume
            reduction += psif[fID]*nsign
        end
        phi.values[i] = reduction/volume # divide only once
    end
end

# Boundary faces contribution kernel

# each boundary cell adds its boundary faces in face order (no atomics: deterministic)
@kernel function div_noS_boundary_faces_contribution_kernel!(
    faces, cells, phi, psif, boundary_cells, boundary_cell_faces_range, boundary_cell_faces)
    j = @index(Global)
    
    @inbounds begin
        cID = boundary_cells[j]
        volume = cells.volume[cID]
        for k ∈ boundary_cell_faces_range[j]
            phi.values[cID] += psif[boundary_cell_faces[k]]/volume
        end
    end
end
# NEW SECTION: viscous work

"""
    viscous_work!(mesh, Phi, mueff, mueff_cell, U, Uf, gradU, mdotf, U_BCs, time)

Viscous work ∇·(τ·U) per cell as Σ_f U_f⋅F_f/V, `F_f` the momentum viscous face force (Laplacian plus transpose
stress, as the momentum equation has it) and `U_f` upwinded by `mdotf`. Boundary faces use the velocity condition's
`boundary_gradient` at `time`, periodic faces the internal-face force of the pair; slip, symmetry and empty faces do
no work.
"""
function viscous_work!(mesh, Phi::ScalarField, mueff, mueff_cell, U, Uf, gradU, mdotf, U_BCs, time)
    (; cells, cell_faces, cell_nsign, faces, face_gDiff) = mesh
    stress = TransposeStress(gradU.result, mueff_cell.values)
    launch!(_viscous_work_cells!, length(cells), Phi.values, mueff.values, stress, U, mdotf.values, face_gDiff,
        cells, cell_faces, cell_nsign, faces)
    for BC ∈ U_BCs
        _viscous_work_boundary!(Phi.values, mueff.values, stress, U, Uf, mdotf.values, BC, time, mesh)
    end
    nothing
end

# each face force is evaluated in its owner's orientation, so the two cells of a face see opposite forces
@kernel inbounds=true function _viscous_work_cells!(
    Phi, mueff, stress, U, mdotf, gDiff, cells::AbstractArray{Cell{TF,SV,UR}}, cell_faces, cell_nsign, faces
    ) where {TF,SV,UR}
    i = @index(Global)
    work = zero(TF)
    for fi ∈ cells.faces_range[i]
        fID = cell_faces[fi]
        o, n = faces.ownerCells[fID]
        Uup = mdotf[fID] >= zero(TF) ? U[o] : U[n]
        work += cell_nsign[fi]*(Uup⋅viscous_force(stress, mueff, U, faces, gDiff, fID))
    end
    Phi[i] = work/cells.volume[i]
end

_viscous_work_boundary!(Phi, mueff, stress, U, Uf, mdotf, ::Union{Slip,Symmetry,Empty}, time, mesh) = nothing

function _viscous_work_boundary!(Phi, mueff, stress, U, Uf, mdotf, BC::Union{Periodic,PeriodicParent}, time, mesh)
    IDs_range = patch_faces(BC)
    isempty(IDs_range) && return nothing
    (; face_map, transform) = BC.value
    (; cells, faces, boundary_cells, boundary_cell_faces_range, boundary_cell_faces) = mesh
    # the partner cell centre is shifted by -distance seen from the parent patch, +distance from the other
    shift = BC isa PeriodicParent ? -transform.distance : transform.distance
    launch!(_viscous_work_periodic_kernel!, length(boundary_cells), Phi, mueff, stress, U, mdotf, BC, IDs_range, shift,
        cells, faces, boundary_cells, boundary_cell_faces_range, boundary_cell_faces)
end

# Periodic face: internal-face work with the matched face's owner as neighbour (Laplacian coefficient and viscosity of
# the parent face, the transpose stress of the periodic momentum flux); the upwind cell follows the parent face's mass
# flux, so both faces of a pair use the same velocity and opposite forces.
@kernel inbounds=true function _viscous_work_periodic_kernel!(Phi, mueff, stress, U, mdotf, BC, IDs_range, shift,
    cells::AbstractArray{Cell{TF,SV,UR}}, faces, boundary_cells, boundary_cell_faces_range, boundary_cell_faces
    ) where {TF,SV,UR}
    j = @index(Global)
    cID = boundary_cells[j]
    isparent = BC isa PeriodicParent
    for k ∈ boundary_cell_faces_range[j]
        fID = boundary_cell_faces[k]
        fID ∈ IDs_range || continue
        i = fID - first(IDs_range) + 1
        pfID = BC.value.face_map[i]
        pcID = faces.ownerCells[pfID][1]
        Ui, Un = U[cID], U[pcID]
        fP = isparent ? fID : pfID
        gD = faces.area[fP]/(abs(faces.normal[fP]⋅faces.e[fP])*norm(cells.centre[pcID] + shift - cells.centre[cID]))
        force = mueff[fP]*gD*(Un - Ui) + explicit_flux(stress, (; flux=mueff), BC, cells, faces, cID, fID, i)
        # parent mass flux, positive out of the parent cell; at zero flux both faces take the parent cell
        out = isparent ? mdotf[fID] >= zero(TF) : -mdotf[pfID] > zero(TF)
        Uup = out ? Ui : Un
        Phi[cID] += (Uup⋅force)/cells.volume[cID]
    end
end

# one work item per boundary cell adds its faces of this patch in face order (deterministic)
function _viscous_work_boundary!(Phi, mueff, stress, U, Uf, mdotf, BC, time, mesh)
    IDs_range = patch_faces(BC)
    isempty(IDs_range) && return nothing
    (; cells, faces, boundary_cells, boundary_cell_faces_range, boundary_cell_faces) = mesh
    launch!(_viscous_work_boundary_kernel!, length(boundary_cells), Phi, mueff, stress.grad, U, Uf, BC, IDs_range,
        cells, faces, time, boundary_cells, boundary_cell_faces_range, boundary_cell_faces)
end

@kernel inbounds=true function _viscous_work_boundary_kernel!(Phi, mueff, gradU, U, Uf, BC, IDs_range, cells, faces, time,
    boundary_cells, boundary_cell_faces_range, boundary_cell_faces)
    j = @index(Global)
    cID = boundary_cells[j]
    for k ∈ boundary_cell_faces_range[j]
        fID = boundary_cell_faces[k]
        fID ∈ IDs_range || continue
        τn = mueff[fID]*boundary_stress(BC, U[cID], gradU[cID], faces, fID, time)
        Phi[cID] += (Uf[fID]⋅τn)*(faces.area[fID]/cells.volume[cID])
    end
end

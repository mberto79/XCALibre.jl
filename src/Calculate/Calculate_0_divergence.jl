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
# Divergence of a cell tensor field scaled by a face coefficient

"""
    div!(mesh, phi::VectorField, Γf, tensor, BCs, config; Γc=nothing)

Cell values on `mesh` of ∇·(Γ tensor): `phi[i] = (1/V_i) Σ_f Γf[f] (tensor_f ⋅ S_f)`, where `tensor` is any
cell tensor field indexed as `tensor[i]` (including lazy forms such as `Dev2(transpose(gradU))`) and
`S_f` is the outward face area vector. At internal faces `tensor_f` is the linear interpolation
of the two cell values with the mesh weights; at boundary faces it is the owner-cell value.
With a cell coefficient `Γc` (any cell-indexable value, e.g. ν + ν_t) internal faces take the
interpolated product, `w Γc[P] tensor[P] + (1 - w) Γc[N] tensor[N]`, i.e. the face value of
the cell flux tensor Γ·tensor; boundary faces keep `Γf[f]` times the owner value, and periodic
faces take the internal-face value between the two cells of the pair. Interpolating
Γ and the tensor separately instead lets a large neighbour viscosity multiply the steep
gradient of a thin near-wall cell (a face weight close to 1 on the thin side), which makes an
explicit source built this way unstable.
Faces of `Slip`, `Symmetry` and `Empty` boundaries carry no flux. `BCs` are the boundary
conditions of the field `tensor` derives from (e.g. `boundaries.U`). Ghost cells of a
distributed mesh must hold current values of `tensor`.
"""
function div!(mesh::AbstractMesh, phi::VectorField, Γf, tensor, BCs, config; Γc=nothing)
    (; cells, cell_faces, cell_nsign, faces) = mesh

    launch!(_div_tensor_cells!, length(cells), phi, Γf, Γc, tensor, cells, cell_faces, cell_nsign, faces)

    for BC ∈ BCs
        _div_tensor_boundary!(phi, Γf, Γc, tensor, BC, mesh)
    end
    nothing
end

# each cell sums the fluxes through its internal faces
# Γ times the face tensor: face coefficient times interpolated tensor, or the interpolated
# product of cell coefficient and tensor
@inline _face_flux_tensor(Γf, ::Nothing, fID, wi, Γi, Ti, nID, Tn) = Γf[fID]*(wi*Ti + (one(wi) - wi)*Tn)
@inline _face_flux_tensor(Γf, Γc, fID, wi, Γi, Ti, nID, Tn) =
    wi*Γi*Ti + (one(wi) - wi)*_cell_coefficient(Γc, nID, typeof(wi))*Tn

@inline _cell_coefficient(::Nothing, i, ::Type{TF}) where TF = zero(TF)
@inline _cell_coefficient(Γc, i, ::Type{TF}) where TF = TF(Γc[i])

@kernel inbounds=true function _div_tensor_cells!(
    phi, Γf, Γc, tensor, cells::AbstractArray{Cell{TF,SV,UR}}, cell_faces, cell_nsign, faces
    ) where {TF,SV,UR}
    i = @index(Global)
    volume, faces_range = cells.volume[i], cells.faces_range[i]
    Ti = tensor[i]
    Γi = _cell_coefficient(Γc, i, TF)
    flux_sum = zero(SVector{3,TF})
    for fi ∈ faces_range
        fID = cell_faces[fi]
        nsign = cell_nsign[fi]
        ownerCells, area, normal, weight = faces.ownerCells[fID], faces.area[fID], faces.normal[fID], faces.weight[fID]
        # weight is the owner's (ownerCells[1]) share of the face value
        owner = ownerCells[1] == i
        wi = owner ? weight : one(TF) - weight
        nID = owner ? ownerCells[2] : ownerCells[1]
        ΓTf = _face_flux_tensor(Γf, Γc, fID, wi, Γi, Ti, nID, tensor[nID])
        flux_sum += (ΓTf*normal)*(area*nsign)
    end
    phi[i] = flux_sum/volume
end

_div_tensor_boundary!(phi, Γf, Γc, tensor, ::Union{Slip,Symmetry,Empty}, mesh) =
    nothing

# periodic faces take the internal-face value from the two cells of the pair, so the fluxes of
# matched faces are equal and opposite
_div_tensor_boundary!(phi, Γf, Γc, tensor, BC::Union{Periodic,PeriodicParent}, mesh) =
    div_tensor_periodic!(phi, Γf, Γc, tensor, BC, mesh)

# boundary faces add their flux to the owner cell (normals point out of the domain); one work item
# per boundary cell adds its faces of this patch in face order, so the sum is deterministic
function _div_tensor_boundary!(phi, Γf, Γc, tensor, BC, mesh)
    IDs_range = patch_faces(BC)
    isempty(IDs_range) && return nothing
    (; cells, faces, boundary_cells, boundary_cell_faces_range, boundary_cell_faces) = mesh
    launch!(_div_tensor_boundary_kernel!, length(boundary_cells), phi, Γf, tensor, IDs_range, cells, faces,
        boundary_cells, boundary_cell_faces_range, boundary_cell_faces)
end

@kernel inbounds=true function _div_tensor_boundary_kernel!(phi, Γf, tensor, IDs_range, cells, faces,
    boundary_cells, boundary_cell_faces_range, boundary_cell_faces)
    j = @index(Global)
    cID = boundary_cells[j]
    for k ∈ boundary_cell_faces_range[j]
        fID = boundary_cell_faces[k]
        fID ∈ IDs_range || continue
        flux = Γf[fID]*(tensor[cID]*faces.normal[fID])*(faces.area[fID]/cells.volume[cID])
        phi.x[cID] += flux[1]
        phi.y[cID] += flux[2]
        phi.z[cID] += flux[3]
    end
end

# Periodic face: Γ (parent face) times the tensor interpolated between the owner cells of the pair
# with face-distance weights; both faces get the same face tensor, so their fluxes cancel as at an internal face.
function div_tensor_periodic!(phi, Γf, Γc, tensor, BC, mesh)
    IDs_range = patch_faces(BC)
    isempty(IDs_range) && return nothing
    (; cells, faces, boundary_cells, boundary_cell_faces_range, boundary_cell_faces) = mesh
    launch!(_div_tensor_periodic_kernel!, length(boundary_cells),
        phi, Γf, Γc, tensor, IDs_range, BC.value.face_map, BC isa PeriodicParent, cells, faces,
        boundary_cells, boundary_cell_faces_range, boundary_cell_faces)
end

# one work item per boundary cell adds its faces of this patch in face order (deterministic)
@kernel inbounds=true function _div_tensor_periodic_kernel!(
    phi, Γf, Γc, tensor, IDs_range, face_map, isparent, cells::AbstractArray{Cell{TF,SV,UR}}, faces,
    boundary_cells, boundary_cell_faces_range, boundary_cell_faces) where {TF,SV,UR}
    j = @index(Global)
    cID = boundary_cells[j]
    for k ∈ boundary_cell_faces_range[j]
        fID = boundary_cell_faces[k]
        fID ∈ IDs_range || continue
        pfID = face_map[fID - first(IDs_range) + 1]
        pcID = faces.ownerCells[pfID][1]
        delta, pdelta = faces.delta[fID], faces.delta[pfID]
        w = pdelta/(delta + pdelta) # share of the owner cell
        ΓTf = _face_flux_tensor(Γf, Γc, isparent ? fID : pfID, w, _cell_coefficient(Γc, cID, TF), tensor[cID], pcID, tensor[pcID])
        flux = (ΓTf*faces.normal[fID])*(faces.area[fID]/cells.volume[cID])
        phi.x[cID] += flux[1]
        phi.y[cID] += flux[2]
        phi.z[cID] += flux[3]
    end
end

# NEW SECTION: viscous work

"""
    viscous_work!(mesh, Phi, mueff, mueff_cell, U, Uf, gradU, mdotf, U_BCs, time)

Viscous work ∇·(τ·U) per cell as Σ_f U_f⋅F_f/V, `F_f` the momentum viscous face force (Laplacian plus transpose
stress) and `U_f` upwinded by `mdotf`. Boundary faces use the velocity condition's `boundary_gradient` at `time`,
periodic faces the internal-face force of the pair; slip, symmetry and empty faces do no work.
"""
function viscous_work!(mesh, Phi::ScalarField, mueff, mueff_cell, U, Uf, gradU, mdotf, U_BCs, time)
    (; cells, cell_faces, cell_nsign, faces, face_gDiff) = mesh
    G = gradU.result
    launch!(_viscous_work_cells!, length(cells), Phi.values, mueff.values, mueff_cell.values, G, U, mdotf.values,
        face_gDiff, cells, cell_faces, cell_nsign, faces)
    for BC ∈ U_BCs
        _viscous_work_boundary!(
            Phi.values, mueff.values, mueff_cell.values, G, U, Uf, mdotf.values, BC, time, mesh)
    end
    nothing
end

# stress per unit viscosity, τ/μ_eff, from G[i,j] = ∂U_i/∂x_j
@inline _stress(G, ::Type{TF}) where TF = G + G' - (TF(2)/3)*tr(G)*I

@kernel inbounds=true function _viscous_work_cells!(
    Phi, mueff, mueffc, gradU, U, mdotf, gDiff, cells::AbstractArray{Cell{TF,SV,UR}}, cell_faces, cell_nsign, faces
    ) where {TF,SV,UR}
    i = @index(Global)
    volume, faces_range = cells.volume[i], cells.faces_range[i]
    Ti = dev2(gradU[i]')
    μi = _cell_coefficient(mueffc, i, TF)
    Ui = U[i]
    work = zero(TF)
    for fi ∈ faces_range
        fID = cell_faces[fi]
        nsign = cell_nsign[fi]
        ownerCells, area, normal, weight = faces.ownerCells[fID], faces.area[fID], faces.normal[fID], faces.weight[fID]
        owner = ownerCells[1] == i
        wi = owner ? weight : one(TF) - weight
        nID = owner ? ownerCells[2] : ownerCells[1]
        Un = U[nID]
        Tt = _face_flux_tensor(nothing, mueffc, fID, wi, μi, Ti, nID, dev2(gradU[nID]'))
        force = mueff[fID]*gDiff[fID]*(Un - Ui) + (Tt*normal)*(area*nsign)
        Uup = mdotf[fID] >= zero(TF) ? U[ownerCells[1]] : U[ownerCells[2]]
        work += Uup⋅force
    end
    Phi[i] = work/volume
end

_viscous_work_boundary!(
    Phi, mueff, mueffc, gradU, U, Uf, mdotf, ::Union{Slip,Symmetry,Empty}, time, mesh) =
    nothing

function _viscous_work_boundary!(
    Phi, mueff, mueffc, gradU, U, Uf, mdotf, BC::Union{Periodic,PeriodicParent}, time, mesh)
    IDs_range = patch_faces(BC)
    isempty(IDs_range) && return nothing
    (; face_map, transform) = BC.value
    (; cells, faces, boundary_cells, boundary_cell_faces_range, boundary_cell_faces) = mesh
    # the partner cell centre is shifted by -distance seen from the parent patch, +distance from the other
    shift = BC isa PeriodicParent ? -transform.distance : transform.distance
    launch!(_viscous_work_periodic_kernel!, length(boundary_cells),
        Phi, mueff, mueffc, gradU, U, mdotf, IDs_range, face_map, shift, BC isa PeriodicParent, cells, faces,
        boundary_cells, boundary_cell_faces_range, boundary_cell_faces)
end

# Periodic face: internal-face work with the matched face's owner as neighbour (Laplacian coefficient
# and viscosity of the parent face, interpolated transpose part); the upwind cell follows the parent
# face's mass flux, so both faces of a pair use the same velocity and opposite forces.
@kernel inbounds=true function _viscous_work_periodic_kernel!(
    Phi, mueff, mueffc, gradU, U, mdotf, IDs_range, face_map, shift, isparent,
    cells::AbstractArray{Cell{TF,SV,UR}}, faces,
    boundary_cells, boundary_cell_faces_range, boundary_cell_faces) where {TF,SV,UR}
    j = @index(Global)
    cID = boundary_cells[j]
    for k ∈ boundary_cell_faces_range[j]
        fID = boundary_cell_faces[k]
        fID ∈ IDs_range || continue
        pfID = face_map[fID - first(IDs_range) + 1]
        pcID = faces.ownerCells[pfID][1]
        area, normal = faces.area[fID], faces.normal[fID]
        delta, pdelta = faces.delta[fID], faces.delta[pfID]
        w = pdelta/(delta + pdelta) # share of the owner cell
        Ui, Un = U[cID], U[pcID]
        fP = isparent ? fID : pfID
        gD = faces.area[fP]/(abs(faces.normal[fP]⋅faces.e[fP])*norm(cells.centre[pcID] + shift - cells.centre[cID]))
        Tt = _face_flux_tensor(nothing, mueffc, fID, w, _cell_coefficient(mueffc, cID, TF),
            dev2(gradU[cID]'), pcID, dev2(gradU[pcID]'))
        force = mueff[fP]*gD*(Un - Ui) + (Tt*normal)*area
        # parent mass flux, positive out of the parent cell; at zero flux both faces take the parent cell
        out = isparent ? mdotf[fID] >= zero(TF) : -mdotf[pfID] > zero(TF)
        Uup = out ? Ui : Un
        Phi[cID] += (Uup⋅force)/cells.volume[cID]
    end
end

# one work item per boundary cell adds its faces of this patch in face order (deterministic)
function _viscous_work_boundary!(
    Phi, mueff, mueffc, gradU, U, Uf, mdotf, BC, time, mesh)
    IDs_range = patch_faces(BC)
    isempty(IDs_range) && return nothing
    (; cells, faces, boundary_cells, boundary_cell_faces_range, boundary_cell_faces) = mesh
    launch!(_viscous_work_boundary_kernel!, length(boundary_cells),
        Phi, mueff, gradU, U, Uf, BC, IDs_range, cells, faces, time,
        boundary_cells, boundary_cell_faces_range, boundary_cell_faces)
end

@kernel inbounds=true function _viscous_work_boundary_kernel!(Phi, mueff, gradU, U, Uf, BC, IDs_range, cells, faces, time,
    boundary_cells, boundary_cell_faces_range, boundary_cell_faces)
    j = @index(Global)
    cID = boundary_cells[j]
    for k ∈ boundary_cell_faces_range[j]
        fID = boundary_cell_faces[k]
        fID ∈ IDs_range || continue
        normal, area = faces.normal[fID], faces.area[fID]
        Mb = boundary_gradient(BC, U[cID], gradU[cID], faces, fID, time)
        τb = mueff[fID]*_stress(Mb, typeof(area))
        Phi[cID] += (Uf[fID]⋅(τb*normal))*(area/cells.volume[cID])
    end
end

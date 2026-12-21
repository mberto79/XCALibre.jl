export Periodic, PeriodicParent, PeriodicConnectivity
export PeriodicPair, periodic_pair
export LinearTransform
import XCALibre.ModelFramework: _extend_matrix, couples_cells

abstract type AbstractPeriodic <: AbstractPhysicalConstraint end


"""
    Periodic(patch1, patch2; tol=1e-7)

Couples two conformal patches, given in the conditions of every field,
`boundaries = (U = [Periodic(:top, :bottom), ...], ...)`: the faces of `patch1` translated onto those of
`patch2` (matched to `tol`) take the values of the cells across the pair.
"""
struct Periodic{P,V} <: AbstractPeriodic
    patch::P
    value::V
end
Periodic(patch1::Symbol, patch2::Symbol; tol=1e-7) = PeriodicPair(patch1, patch2, tol)

# a pair as given; bind replaces it with the two coupled patch conditions (`periodic_pair`)
struct PeriodicPair{T}
    patch1::Symbol
    patch2::Symbol
    tol::T
end
# matched on the host, the pair then moved to the mesh backend
periodic_pair(p::PeriodicPair, mesh) = construct_periodic(_host_mesh(mesh), _get_backend(mesh), p.patch1, p.patch2; p.tol)

struct PeriodicParent{P,V} <: AbstractPeriodic
    patch::P
    value::V
end

@kwdef struct PeriodicValue{I<:Integer,T,VI,B}
    patchID::I
    transform::T
    face_map::VI
    isparent::B
end
Adapt.@adapt_structure PeriodicValue

@kwdef struct LinearTransform{T<:AbstractVector}
    distance::T
end
Adapt.Adapt.@adapt_structure LinearTransform

adapt_value(value::PeriodicValue, mesh) = begin
    I = _get_int(mesh)
    F = value_type(mesh)
    (; patchID, transform, face_map, isparent)  = value
    (; distance) = transform
    @allowscalar PeriodicValue(
        I(patchID), 
        LinearTransform(SVector{3,F}(distance)), 
        I.(face_map), 
        isparent
    )
end

struct PeriodicConnectivity{I}
    i::I
    j::I
end
Adapt.@adapt_structure PeriodicConnectivity

# the (parent, child) conditions of a periodic patch pair, faces matched within `tol`
function construct_periodic(mesh, backend, patch1::Symbol, patch2::Symbol; tol=1e-7)

    (; faces, boundaries) = mesh

    # Get Patch Indices
    boundary_info = boundary_map(mesh)
    idx1 = boundary_index(boundary_info, patch1)
    idx2 = boundary_index(boundary_info, patch2)
    
    global_ids1 = boundaries[idx1].IDs_range
    global_ids2 = boundaries[idx2].IDs_range

    nfaces = length(global_ids1)
    length(global_ids2) == nfaces || error(
        "Periodic mismatch: Patch $patch1 has $(length(global_ids1)) faces, but $patch2 has $(length(global_ids2))")

    # empty patch pair (distributed rank owning no periodic faces) → no-op BCs
    if nfaces == 0
        F = value_type(mesh)
        transform = LinearTransform(SVector{3,F}(0, 0, 0))
        values1 = PeriodicValue(
            patchID=idx2, transform=transform, face_map=_get_int(mesh)[], isparent=true)
        values2 = PeriodicValue(
            patchID=idx1, transform=transform, face_map=_get_int(mesh)[], isparent=false)
        return (adapt(backend, PeriodicParent(patch1, values1)),
                adapt(backend, Periodic(patch2, values2)))
    end

    # Extract Centers
    centers1 = [faces[id].centre for id in global_ids1]
    centers2 = [faces[id].centre for id in global_ids2]

    # Calculate Translation Vector (Difference between centroids)
    center_mass1 = mean(centers1)
    center_mass2 = mean(centers2)
    translation_vec = center_mass2 - center_mass1 
    @info "Translating patches by $translation_vec"
    
    # Shift Patch 1 to overlap Patch 2 to define the "Target" points for Patch 2
    targets = centers1 .+ Ref(translation_vec)

    # Find largest search direction
    min_bound = minimum(targets)
    max_bound = maximum(targets)
    extent = max_bound - min_bound
    
    # Find the index with the largest extent
    sort_axis = argmax([extent[1], extent[2], extent[3]])
    
    # Sort both lists by the largest axis by extent
    # p_idx stores the permutation to get back to original order
    p1_idx = sortperm(targets,  by = p -> p[sort_axis])
    p2_idx = sortperm(centers2, by = p -> p[sort_axis])
    
    # Create sorted views for the search
    targets_sorted = targets[p1_idx]
    sources_sorted = centers2[p2_idx]

    faceAddress1 = zeros(_get_int(mesh), nfaces)
    faceAddress2 = zeros(_get_int(mesh), nfaces)
    
    # Sliding Window Search
    search_start = 1
    for i in 1:nfaces
        target_pt = targets_sorted[i]
        target_val = target_pt[sort_axis]
        
        # Advance the window start
        while search_start <= nfaces && sources_sorted[search_start][sort_axis] < target_val - tol
            search_start += 1
        end
        
        # Contral and store variables
        best_dist = Inf
        best_match_idx = -1
        
        # Check all candidates in the sorted window
        for j in search_start:nfaces
            source_pt = sources_sorted[j]
            axis_dist = source_pt[sort_axis] - target_val
            
            # If the axis distance alone exceeds tolerance, 
            # no further points in the sorted list can possibly be matches.
            if axis_dist > tol
                break
            end
            
            # Calculate 3D distance
            dist = norm(target_pt - source_pt)
            
            # Logic: We want the CLOSEST match within tolerance
            if dist < best_dist
                best_dist = dist
                best_match_idx = j
            end
        end
        
        # Verification Step
        if best_match_idx != -1 && best_dist < tol
             # MATCH FOUND: Map the IDs
             orig_local_idx1 = p1_idx[i]
             orig_local_idx2 = p2_idx[best_match_idx]
             
             global_id1 = global_ids1[orig_local_idx1]
             global_id2 = global_ids2[orig_local_idx2]
             
             faceAddress1[orig_local_idx1] = global_id2
             faceAddress2[orig_local_idx2] = global_id1
        else
            error("Periodic mismatch at Face $i. \nTarget: $target_pt \nNo match found closer than tolerance $tol")
        end
    end

    # Construct periodic boundaries and adapt to target backend
    transform = LinearTransform(translation_vec) # transformation applied
    values1 = PeriodicValue(
        patchID=idx2, transform=transform, face_map=faceAddress1, isparent=true)
    values2 = PeriodicValue(
        patchID=idx1, transform=transform, face_map=faceAddress2, isparent=false)

    periodic1 = adapt(backend, PeriodicParent(patch1, values1))
    periodic2 = adapt(backend, Periodic(patch2, values2))
    
    return (periodic1, periodic2)
end

# keeps its own matrix bodies until stage 12 gives periodic pairs connections
@inline boundary_law(::AbstractPeriodic, face, data, step) = nothing

couples_cells(::PeriodicParent) = true
_extend_matrix(BC::PeriodicParent, mesh,  i, j) = begin
    i_ext, j_ext = periodic_matrix_connectivity(BC, mesh)
    return [i; i_ext], [j; j_ext]
end

function periodic_matrix_connectivity(BC::PeriodicParent, mesh)
    (; faces, boundaries) = mesh

    # Copy to CPU: this is a temporary fix and should be re-thought avoiding data transfer
    BC_cpu = adapt(CPU(), BC)
    faces_cpu = adapt(CPU(), faces)
    boundaries_cpu = adapt(CPU(), boundaries)
    BC1 = boundaries_cpu[patch_index(BC)].IDs_range

    fmap1 = BC_cpu.value.face_map
    i = zeros(_get_int(mesh), 2*length(fmap1))
    j = zeros(_get_int(mesh), 2*length(fmap1))

    nindex = 0
    for (fID1, fID2) ∈ zip(BC1, fmap1)
        face1 = faces_cpu[fID1]
        face2 = faces_cpu[fID2]
        cID1 = face1.ownerCells[1]
        cID2 = face2.ownerCells[1]

        nindex += 1
        i[nindex] = cID1
        j[nindex] = cID2

        nindex += 1
        i[nindex] = cID2
        j[nindex] = cID1
    end

    return i, j
end

# NEW SECTION: connection data

connection(bc::PeriodicParent) = (patch_faces(bc), bc.value.face_map, bc.value.transform)
is_connection(::AbstractPeriodic) = true

# |E_f| and the cell distance Δ of a face pair, as in the periodic Laplacian
@inline function connection_distance(faces, cells, fID, cID, pcID, transform)
    Sf = faces.area[fID]*faces.normal[fID]
    e = faces.e[fID]
    Ef = ((Sf⋅Sf)/(Sf⋅e))*e
    norm(Ef), norm((cells.centre[pcID] - transform.distance) - cells.centre[cID])
end

# a face pair seen from the parent cell P (face fID) as an interior face to the cell across N, moved back by
# `transform`: the properties of `OrientedFace`, with the weight defined as for an interior face
struct ConnectionFace{FS,CS,I,C,T}
    faces::FS
    cells::CS
    fID::I
    P::C
    N::C
    transform::T
end
@inline Base.getproperty(f::ConnectionFace, s::Symbol) = _pair_property(f, Val(s))
@inline _centre_N(f) = getfield(f, :cells).centre[getfield(f, :N)] - getfield(f, :transform).distance
@inline _face_centre(f) = getfield(f, :faces).centre[getfield(f, :fID)]
@inline _centre_P(f) = getfield(f, :cells).centre[getfield(f, :P)]
@inline _normal(f) = getfield(f, :faces).normal[getfield(f, :fID)]
@inline _pair_property(f, ::Val{:dP}) = _face_centre(f) - _centre_P(f)
@inline _pair_property(f, ::Val{:dN}) = _face_centre(f) - _centre_N(f)
@inline _pair_property(f, ::Val{:dPN}) = _centre_N(f) - _centre_P(f)
@inline _pair_property(f, ::Val{:normal}) = _normal(f)
@inline _pair_property(f, ::Val{:area}) = getfield(f, :faces).area[getfield(f, :fID)]
# no getproperty inside: nested getproperty calls defeat GPU inference
@inline _pair_property(f, ::Val{:weight}) =
    weight_delta_e(_face_centre(f) - _centre_P(f), _face_centre(f) - _centre_N(f), _centre_N(f) - _centre_P(f), _normal(f))[1]

# the parent face and cell of the pair, and the cell across, seen from either patch
@inline function _periodic_pair(bc::AbstractPeriodic, faces, cellID, fID, i)
    pfID = bc.value.face_map[i] # face on the other side
    pcellID = faces.ownerCells[pfID][1]
    bc isa PeriodicParent ? (fID, cellID, pcellID) : (pfID, pcellID, cellID)
end

# Both patches take the parent face's coefficients; each writes only its own row (one writer per
# entry). Parent cell P, cell C across: row P gets A[P,P] += ac, A[P,C] += an; row C gets
# A[C,C] += -an, A[C,P] += -ac. Returns this side's diagonal (b gets nothing).
@inline function _periodic_row!(bc::AbstractPeriodic, nzval, rowptr, colval, cellID, fP, cP, cC, ac, an)
    if bc isa PeriodicParent
        nzval[spindex(rowptr, colval, cellID, cC)] += an
        return ac, zero(ac)
    else
        nzval[spindex(rowptr, colval, cellID, cP)] += -ac
        return -an, zero(an)
    end
end

# linear interpolation weights of the parent cell and the cell across at the parent face
@inline _periodic_weights(bc, cells, faces, fP, cP, cC) =
    face_weights(Linear(), ConnectionFace(faces, cells, fP, cP, cC, bc.value.transform), nothing)

@define_boundary Union{PeriodicParent,Periodic} Laplacian{Linear} begin
    fP, cP, cC = _periodic_pair(bc, faces, cellID, fID, i)
    Ef_mag, Δ = connection_distance(faces, cells, fP, cP, cC, bc.value.transform)
    gamma = -term.sign*(term.flux[fP]*Ef_mag)/Δ

    _periodic_row!(bc, nzval, rowptr, colval, cellID, fP, cP, cC, gamma, -gamma)
end

# explicit fluxes at a pair: the transpose stress of the pair's interior face; no non-orthogonal correction
# until connections (stage 12)
@inline function (bc::Union{PeriodicParent,Periodic})(
    term::Operator{F,P,I,Laplacian{Linear},<:Tuple{Any,Vararg}}, colval, rowptr, nzval, cellID, zcellID,
    cells::AbstractVector{<:Cell{TF}}, faces, fID, i, component, time
    ) where {F,P,I,TF}
    implicit = Operator(term.flux, term.phi, term.sign, term.type)
    ap, bp = bc(implicit, colval, rowptr, nzval, cellID, zcellID, cells, faces, fID, i, component, time)
    ap, _explicit_rhs(bp, _explicit_sum(term.grad, term, bc, cells, faces, cellID, fID, i), term.sign, component)
end

@inline explicit_flux(::NonOrthogonal, t, bc::Union{PeriodicParent,Periodic}, cells, faces, cID, fID, i) = nothing

# Γ of the parent face, the product interpolated with face-distance weights: both faces take the same face tensor
@inline function explicit_flux(
    p::TransposeStress, t, bc::Union{PeriodicParent,Periodic}, cells::AbstractVector{<:Cell{TF}}, faces, cID, fID, i) where TF
    pfID = bc.value.face_map[i]
    pcID = faces.ownerCells[pfID][1]
    delta, pdelta = faces.delta[fID], faces.delta[pfID]
    w = pdelta/(delta + pdelta) # share of the owner cell
    fP = bc isa PeriodicParent ? fID : pfID
    μT = _stress_product(p.cell, t.flux, fP, cID, pcID, w, dev2(p.grad[cID]'), dev2(p.grad[pcID]'))
    (μT*faces.normal[fID])*faces.area[fID]
end

# the gradients of the pair's two cells weighted as the transpose stress's, K of the parent face
@inline function explicit_flux(
    p::CrossDiffusion, t, bc::Union{PeriodicParent,Periodic}, cells::AbstractVector{<:Cell{TF}}, faces, cID, fID, i) where TF
    pfID = bc.value.face_map[i]
    pcID = faces.ownerCells[pfID][1]
    delta, pdelta = faces.delta[fID], faces.delta[pfID]
    w = pdelta/(delta + pdelta)
    fP = bc isa PeriodicParent ? fID : pfID
    cross_diffusion(p.K[fP], faces.normal[fID], w*p.grad[cID] + (one(w) - w)*p.grad[pcID], faces.area[fID])
end

# the pair's flux of a Laplacian term into cellID, as the periodic matrix row (its coefficient's rounding too) and explicit parts give it
@inline function face_flux(term::Operator{F,P,I,<:Laplacian}, bc::Union{PeriodicParent,Periodic}, cells, faces, cID, fID, i) where {F,P,I}
    fP, cP, cC = _periodic_pair(bc, faces, cID, fID, i)
    Ef_mag, Δ = connection_distance(faces, cells, fP, cP, cC, bc.value.transform)
    across = bc isa PeriodicParent ? cC : cP
    _add_flux((term.flux[fP]*Ef_mag)/Δ*(term.phi[across] - term.phi[cID]),
        _explicit_sum(term.grad, term, bc, cells, faces, cID, fID, i))
end

@inline function (bc::Union{PeriodicParent,Periodic})(
    term::Operator{F,P,I,<:Divergence{<:Union{Linear,Upwind,LUST}}}, colval, rowptr, nzval, cellID, zcellID,
    cells::AbstractVector{<:Cell{TF}}, faces, fID, i, component, time) where {F,P,I,TF}
    @inbounds begin
        fP, cP, cC = _periodic_pair(bc, faces, cellID, fID, i)
        ac, an = pair_coefficients(term, bc, cells, faces, fP, cP, cC)
        ap, bp = _periodic_row!(bc, nzval, rowptr, colval, cellID, fP, cP, cC, ac, an)
    end
    TF(ap), TF(bp)
end

# the convection coefficients (a_P, a_C) of the parent cell P and the cell across C at a pair, a_P φ_P + a_C φ_C its
# flux out of P: σF times the scheme's weights, upwind by the flux F itself, as on interior faces
@inline function pair_coefficients(term, bc, cells, faces, fP, cP, cC)
    _pair_coefficients(term.type.scheme, term.sign, term.flux[fP], () -> _periodic_weights(bc, cells, faces, fP, cP, cC))
end
@inline _pair_coefficients(::Linear, σ, F, weights) = (mdot = σ*F; (w, wn) = weights(); (mdot*w, mdot*wn))
@inline _pair_coefficients(::Upwind, σ, F, weights) = (σ*max(F, zero(F)), -σ*max(-F, zero(F))) # flow leaves P, C
@inline function _pair_coefficients(::LUST, σ, F, weights)
    acLinear, anLinear = _pair_coefficients(Linear(), σ, F, weights)
    acUpwind, anUpwind = _pair_coefficients(Upwind(), σ, F, weights)
    TF = typeof(F)
    TF(0.75)*acLinear + TF(0.25)*acUpwind, TF(0.75)*anLinear + TF(0.25)*anUpwind
end

# the pair's flux of a term out of the parent cell, sign included, as its matrix rows give it
@inline pair_flux(term::Operator{F,P,I,<:Laplacian}, bc::PeriodicParent, cells, faces, cID, fID, i) where {F,P,I} =
    term.sign*face_flux(term, bc, cells, faces, cID, fID, i)
@inline function pair_flux(term::Operator{F,P,I,<:Divergence}, bc::PeriodicParent, cells, faces, cID, fID, i) where {F,P,I}
    fP, cP, cC = _periodic_pair(bc, faces, cID, fID, i)
    ac, an = pair_coefficients(term, bc, cells, faces, fP, cP, cC)
    ac*term.phi[cP] + an*term.phi[cC]
end

# LUSTLU: LUST coefficients plus the explicit correction of the upwind quarter. Both sides take the
# flux of the parent face, and each adds the correction to its own cell (the kernel writes b only there)
@inline function (bc::AbstractPeriodic)(
    term::Operator{F,P,I,Divergence{LUSTLU}}, colval, rowptr, nzval, cellID, zcellID,
    cells::AbstractVector{<:Cell{TF}}, faces, fID, i, component, time
    ) where {F,P,I,TF}
    ap, bp = bc(_lust(term), colval, rowptr, nzval, cellID, zcellID, cells, faces, fID, i, component, time)
    ap, bp + _periodic_lustlu_source(bc, term, term.grad, cells, faces, cellID, fID, i, component)
end

@inline function _periodic_lustlu_source(
    bc, term, grad, cells::AbstractVector{<:Cell{TF}}, faces, cellID, fID, i, component) where TF
    pfID = bc.value.face_map[i] # face on the other side
    pcellID = faces.ownerCells[pfID][1]
    isparent = bc isa PeriodicParent
    fP, cP, fC, cC = isparent ? (fID, cellID, pfID, pcellID) : (pfID, pcellID, fID, cellID)
    flux = term.sign*term.flux[fP] # out of the parent cell
    fU, uID = term.flux[fP] > zero(flux) ? (fP, cP) : (fC, cC) # upwind by the flux itself, as on interior faces
    δ = _component(reconstruct(grad[uID], faces.centre[fU] - cells.centre[uID]), component)
    source = -flux*TF(0.25)*δ # into the parent cell
    isparent ? source : -source
end

@inline _component(δ, ::Nothing) = δ
@inline _component(δ, component) = δ[component.value]

@define_boundary Union{PeriodicParent,Periodic} Si begin
    0.0, 0.0
end
carries_shear(::AbstractPeriodic) = false

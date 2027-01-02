# Face-based gradient limiter (cf. OpenFOAM faceLimitedGrad): per internal face, owner/neighbour bounds are relaxed by ±(max-min)
# (OpenFOAM k=0.5); each cell keeps the minimum limiter ratio over its faces, then a second kernel scales the gradient.
# Unlike CellBased (strict full-neighbourhood bounds), limiter contributions accumulate from both sides of each face.

export FaceBased

"""
    FaceBased()

Face-based gradient limiter (cf. OpenFOAM faceLimitedGrad), selected with `Schemes(limiter=FaceBased())`.
"""
struct FaceBased <: GradientLimiter end
FaceBased(::AbstractMesh) = throw(Removed08("FaceBased(mesh)", "give `FaceBased()`: limiters take no mesh"))

limiter_work(::FaceBased, mesh) = allocate(_get_backend(mesh), value_type(mesh), length(mesh.cells))

function limit!(lim::FaceBased, ∇φ, φ, limiter)
    (; cells, faces, boundary_cellsID) = ∇φ.mesh
    limiter .= one(eltype(limiter))
    nbfaces = length(boundary_cellsID)
    launch!(_limit_gradient!, length(faces) - nbfaces, lim, limiter, ∇φ, φ, cells, faces, nbfaces)
    launch!(_update_gradient!, length(φ), ∇φ.result, limiter)
    exchange!(∇φ.mesh, ∇φ.result) # ghost limiter values are wrong (partial face lists)
end

@kernel function _update_gradient!(grad, limiter)
    cID = @index(Global)

    @inbounds begin
        grad[cID] *= limiter[cID]
    end
end

@kernel function _limit_gradient!(::FaceBased, limiter, ∇F, F::Field, cells, faces, nbfaces
    ) where {Field<:AbstractScalarField}
    i = @index(Global)
    fID = i + nbfaces

    @inbounds begin
        ownerCells = faces.ownerCells[fID]
        owner1 = ownerCells[1]
        owner2 = ownerCells[2]

        cf = faces.centre[fID]
        c1 = cells.centre[owner1]
        c2 = cells.centre[owner2]
        d1 = (cf - c1)
        d2 = (cf - c2)

        F1 = F[owner1]
        F2 = F[owner2]
        grad1 = ∇F[owner1]
        grad2 = ∇F[owner2]

        minF = min(F1, F2)
        maxF = max(F1, F2)
        deltaF = (maxF - minF)
        minF -= deltaF
        maxF += deltaF

        F1_ext = grad1⋅d1
        F2_ext = grad2⋅d2

        set_limiter(limiter, owner1, maxF, minF, F1_ext, F1)
        set_limiter(limiter, owner2, maxF, minF, F2_ext, F2)
    end
end

# Vector kernel follows OpenFOAM faceLimitedGrad<vector>: the gradient tensor extrapolated to the face centre (tensor*d) sets a direction,
# both cells' values are projected onto it (dot products), and bounds and limiter ratios are computed in that scalar space
# using magSqr(gradf).
@kernel function _limit_gradient!(::FaceBased, limiter, ∇F, F::Field, cells, faces, nbfaces
    ) where {Field<:AbstractVectorField}
    i = @index(Global)
    fID = i + nbfaces

    @inbounds begin
        ownerCells = faces.ownerCells[fID]
        own = ownerCells[1]
        nei = ownerCells[2]

        cf = faces.centre[fID]
        cOwn = cells.centre[own]
        cNei = cells.centre[nei]

        gradOwn = ∇F[own]   # SMatrix{3,3} — gradient tensor
        gradNei = ∇F[nei]
        fOwn = F[own]        # SVector{3} — field value
        fNei = F[nei]

        # --- Owner side ---
        # Extrapolate owner gradient to face centre (tensor × vector → vector)
        gradf = gradOwn * (cf - cOwn)
        # Project both field values onto extrapolation direction (vector ⋅ vector → scalar)
        vsfOwn = gradf ⋅ fOwn
        vsfNei = gradf ⋅ fNei
        # Relaxed bounds in projected space
        maxFace = max(vsfOwn, vsfNei)
        minFace = min(vsfOwn, vsfNei)
        deltaF = maxFace - minFace
        maxFace += deltaF
        minFace -= deltaF
        # Limit using magSqr(gradf) as the extrapolation measure
        set_limiter(limiter, own, maxFace, minFace, gradf ⋅ gradf, vsfOwn)

        # --- Neighbour side ---
        gradf = gradNei * (cf - cNei)
        vsfOwn = gradf ⋅ fOwn
        vsfNei = gradf ⋅ fNei
        maxFace = max(vsfOwn, vsfNei)
        minFace = min(vsfOwn, vsfNei)
        deltaF = maxFace - minFace
        maxFace += deltaF
        minFace -= deltaF
        set_limiter(limiter, nei, maxFace, minFace, gradf ⋅ gradf, vsfNei)
    end
end

atomic_min!(a, i, val) = atomic_replace_while!(<, a, i, val)
atomic_max!(a, i, val) = atomic_replace_while!(>, a, i, val)

function atomic_replace_while!(better, a, i, val)
    old = a[i]
    while better(val, old)
        old, success = Atomix.@atomicreplace a[i] old => val
        !success || break
    end
    return nothing
end

function set_limiter(limiter, cID, Fmax, Fmin, δF, F)
    δmax = Fmax - F
    δmin = Fmin - F
    if δF > δmax
        atomic_min!(limiter, cID, δmax/δF)
    elseif δF < δmin
        atomic_min!(limiter, cID, δmin/δF)
    end
end

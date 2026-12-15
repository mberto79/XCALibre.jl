# export correct_boundaries!
export interpolate!, interpolate_upwind!, interpolate_harmonic!, interpolate_vanleer!
export FaceView

# Temporary functions to extract boundary array
function to_cpu(boundaries::AbstractArray)
    return boundaries
end

# Function to copy from GPU to CPU
function to_cpu(boundaries::AbstractGPUArray)
    # Copy boundaries to CPU
    boundaries_cpu = Array{eltype(boundaries)}(undef, length(boundaries))
    KernelAbstractions.copyto!(CPU(), boundaries_cpu, boundaries)
    return boundaries_cpu
end

## BOUND FACE VALUES

"""
    FaceView(φ; region, bcs=nothing, buffer)
    FaceView(φ; mesh, clock=Clock(F), kwargs...)

The face values of the cell field `φ`, bound to the boundary conditions `bcs` (often those of
another field, e.g. `bcs=boundaries.U` for `Hv`): `interpolate!(φf)` fills `φf.result` with the
linear interpolation and then the boundary values. Without `bcs` boundary faces take the cell value.
`buffer` is the face field written (a new one if not given). With `region=` it takes the region's
mesh and clock, whose time the time-dependent boundary values read; outside a simulation give
`mesh` (and `clock`).
"""
struct FaceView{F,R,B,M,C} <: AbstractField
    field::F
    result::R
    bcs::B
    mesh::M
    clock::C
end
FaceView(φ; region=nothing, mesh=region_mesh(region), bcs=nothing, buffer=_face_buffer(φ, mesh),
    clock=region_clock(region, mesh)) = FaceView(φ, buffer, bcs, mesh, clock)
_face_buffer(::ScalarField, mesh) = FaceScalarField(mesh)
_face_buffer(::VectorField, mesh) = FaceVectorField(mesh)
Adapt.adapt_structure(a::KernelView, v::FaceView) = Adapt.adapt(a, v.result)
Base.broadcastable(v::FaceView) = v.result
Base.@propagate_inbounds Base.getindex(v::FaceView, i::Integer) = v.result[i]

"""
    interpolate!(φf::FaceView)

Fills the bound face values `φf` from its cell field and boundary conditions.
"""
function interpolate!(v::FaceView)
    _interpolate!(v.result, v.field, v.mesh)
    isnothing(v.bcs) || correct_boundaries!(v.result, v.field, v.bcs, v.clock.time, launch_config(v.result))
    nothing
end

## SCALAR INTERPOLATION

interpolate!(phif::FaceScalarField, phi::ScalarField) = _interpolate!(phif, phi, phi.mesh)

function _interpolate!(phif::FaceScalarField, phi::ScalarField, mesh)
    (; cells, faces) = mesh
    launch!(interpolate_Scalar!, length(phif), phif.values, phi.values, cells, faces)
end

@kernel function interpolate_Scalar!(fvals, vals, cells, faces)
    # Define index for thread
    i = @index(Global)

    @inbounds begin
        # Deconstruct faces to use weight and ownerCells in calculations
        weight, ownerCells = faces.weight[i], faces.ownerCells[i]

        # Calculate initial values based on index queried from ownerCells
        owner1 = ownerCells[1]
        owner2 = ownerCells[2]
        phi1 = vals[owner1]
        phi2 = vals[owner2]

        one_minus_weight = one(weight) - weight
        fvals[i] = weight*phi1 + one_minus_weight*phi2 # check weight is used correctly!
    end
end


@inline function _vanleer_component(phi_U, dphi, gp)
    if abs(dphi) < eps(typeof(dphi))
        return phi_U
    else
        r = gp / dphi
        psi = (r + abs(r)) / (one(r) + abs(r))
        return phi_U + psi / 2 * dphi
    end
end

@inline function _vanleer_vector(psi_U, dpsi, grad_proj)
    px = _vanleer_component(psi_U[1], dpsi[1], grad_proj[1])
    py = _vanleer_component(psi_U[2], dpsi[2], grad_proj[2])
    pz = _vanleer_component(psi_U[3], dpsi[3], grad_proj[3])
    return SVector(px, py, pz)
end

## VAN LEER SCALAR INTERPOLATION

function interpolate_vanleer!(phif::FaceScalarField, phi::ScalarField, grad::Grad, mdotf, config)
    vals = phi.values
    fvals = phif.values

    mesh = phif.mesh
    (; faces) = mesh

    launch!(_interpolate_vanleer!, length(faces), fvals, vals, grad, mdotf, faces)
end

@kernel function _interpolate_vanleer!(fvals, vals, grad, mdotf, faces)
    i = @index(Global)

    @inbounds begin
        ownerCells, e, delta = faces.ownerCells[i], faces.e[i], faces.delta[i]

        owner1 = ownerCells[1]
        owner2 = ownerCells[2]

        flux = mdotf[i]

        if owner1 == owner2
            fvals[i] = vals[owner1]
        else
            # Upwind vs downwin based on flux direction
            if flux >= 0.0
                uID = owner1
                dID = owner2
                grad_U = grad[uID]
            else
                uID = owner2
                dID = owner1
                grad_U = -grad[uID]  # flip
            end

            phi_U = vals[uID]
            phi_D = vals[dID]
            dphi = phi_D - phi_U

            grad_proj = 2 * (grad_U ⋅ e) * delta

            fvals[i] = _vanleer_component(phi_U, dphi, grad_proj)
        end
    end
end



## VAN LEER VECTOR INTERPOLATION

function interpolate_vanleer!(psif::FaceVectorField, psi::VectorField, mdotf, config)
    (; mesh) = psif
    (; faces) = mesh

    interpolate!(psif, psi)

    ∇psi = Grad(psi; mesh, scheme=Midpoint(), bcs=Prefilled(), buffer=psif)
    green_gauss!(∇psi, psif, config)

    (; xx, xy, xz, yx, yy, yz, zx, zy, zz) = ∇psi.result

    launch!(_interpolate_vanleer_vector!, length(faces), psif, psi, xx, xy, xz, yx, yy, yz, zx, zy, zz, mdotf, faces)
end

@kernel function _interpolate_vanleer_vector!(
    psif, psi, xx, xy, xz, yx, yy, yz, zx, zy, zz, mdotf, faces)
    i = @index(Global)

    @inbounds begin
        ownerCells, e, delta = faces.ownerCells[i], faces.e[i], faces.delta[i]

        owner1 = ownerCells[1]
        owner2 = ownerCells[2]

        flux = mdotf[i]

        if owner1 == owner2
            psif[i] = psi[owner1]
        else
            if flux >= 0.0
                uID = owner1
                dID = owner2
                se = e
            else
                uID = owner2
                dID = owner1
                se = -e
            end

            psi_U = psi[uID]
            psi_D = psi[dID]

            # Gradient rows for upwind cell
            grad_x = SVector(xx[uID], xy[uID], xz[uID])
            grad_y = SVector(yx[uID], yy[uID], yz[uID])
            grad_z = SVector(zx[uID], zy[uID], zz[uID])

            gp_x = 2 * (grad_x ⋅ se) * delta
            gp_y = 2 * (grad_y ⋅ se) * delta
            gp_z = 2 * (grad_z ⋅ se) * delta

            px = _vanleer_component(psi_U[1], psi_D[1] - psi_U[1], gp_x)
            py = _vanleer_component(psi_U[2], psi_D[2] - psi_U[2], gp_y)
            pz = _vanleer_component(psi_U[3], psi_D[3] - psi_U[3], gp_z)

            psif[i] = SVector(px, py, pz)
        end
    end
end



## UPWIND SCALAR INTERPOLATION

function interpolate_upwind!(phif::FaceScalarField, phi::ScalarField, mdotf, config)
    # Extract values arrays from scalar fields 
    vals = phi.values
    fvals = phif.values

    mesh = phif.mesh
    (; cells, faces) = mesh

    launch!(_interpolate_upwind!, length(faces), fvals, vals, mdotf, faces)
end

@kernel function _interpolate_upwind!(fvals, vals, mdotf, faces)
    i = @index(Global)

    @inbounds begin
        weight, ownerCells, normal = faces.weight[i], faces.ownerCells[i], faces.normal[i]
        F = faces.centre[i]

        owner1 = ownerCells[1] # [o]
        owner2 = ownerCells[2] # [n]

        flux = mdotf[i]

        if owner1 == owner2
            fvals[i] = vals[owner1]
        else
            if flux >= 0.0
                fvals[i] = vals[owner1]
            else
                fvals[i] = vals[owner2]
            end
        end
    end
end


## CONVECTED SCALAR INTERPOLATION

"""
    interpolate!(phif::FaceScalarField, phi::ScalarField, mdotf::FaceScalarField, scheme::Divergence, config)

Internal face values of `phi` convected by the face flux `mdotf` with the face value of the convection
scheme of `scheme`, e.g. `Divergence(LUST())`, so that `mdotf*phif` is the face flux the implicit
operator `Divergence{LUST}(mdotf, phi)` assembles (`face_value`). Boundary face values are left
unchanged. A scheme whose face value needs the cell gradient throws an `ArgumentError`; the energy
equation reconstructs K for `LinearUpwind` and `LimitedLinearUpwind` itself, with the gradient of K.
"""
function interpolate!(phif::FaceScalarField, phi::ScalarField, mdotf::FaceScalarField, scheme::Divergence, config)
    s = scheme.scheme
    # Checked on the host: a throw that names the scheme cannot be compiled into a GPU kernel
    s isa ConvectionScheme && hasmethod(face_weights, Tuple{typeof(s),Any,Any}) && isempty(requires(s)) ||
        throw(ArgumentError(
            "the divergence scheme $(typeof(s)) has no face value without a cell gradient, as the " *
            "kinetic-energy flux of the energy equation needs: he takes schemes without one, and " *
            "LinearUpwind and LimitedLinearUpwind (energy! reconstructs K with its gradient)"))
    (; cells, faces, boundary_cellsID) = phif.mesh
    nbfaces = length(boundary_cellsID)
    launch!(_interpolate_convected!, length(faces) - nbfaces, phif.values, phi.values, mdotf.values, s, cells, faces, nbfaces)
end

@kernel inbounds=true function _interpolate_convected!(fvals, vals, mdotf, scheme, cells, faces, nbfaces)
    j = @index(Global)
    i = j + nbfaces
    owner1, owner2 = faces.ownerCells[i]
    fvals[i] = face_value(scheme, OrientedFace(faces, cells, i, Int8(1)), mdotf[i], CellPair(vals, nothing, owner1, owner2))
end

## UPWIND VECTOR INTERPOLATION

function interpolate_upwind!(phif::FaceVectorField, phi::VectorField, mdotf, config)
    # Extract faces from mesh
    mesh = phif.mesh
    (; cells, faces) = mesh

    launch!(_interpolate_upwind_vec!, length(faces), phif, phi, mdotf, faces)
end

@kernel function _interpolate_upwind_vec!(phif, phi, mdotf, faces)
    i = @index(Global)

    @inbounds begin
        weight, ownerCells, normal = faces.weight[i], faces.ownerCells[i], faces.normal[i]
        # F = faces.centre[i]

        owner1 = ownerCells[1] # [o]
        owner2 = ownerCells[2] # [n]

        flux = mdotf[i]

        if owner1 == owner2
            phif[i] = phi[owner1]
        else
            if flux >= 0.0
                phif[i] = phi[owner1]
            else
                phif[i] = phi[owner2]
            end
        end
    end
end





## HARMONIC SCALAR INTERPOLATION

function interpolate_harmonic!(phif::FaceScalarField, phi::ScalarField, config)
    # Extract values arrays from scalar fields 
    vals = phi.values
    fvals = phif.values

    # Extract faces from mesh
    mesh = phif.mesh
    (; cells, faces) = mesh

    launch!(interpolate_harmonic_Scalar!, length(faces), fvals, vals, cells, faces)
end

@kernel function interpolate_harmonic_Scalar!(fvals, vals, cells, faces)
    # Define index for thread
    i = @index(Global)

    @inbounds begin
        # Deconstruct faces to use weight and ownerCells in calculations
        ownerCells = faces.ownerCells[i]

        # Calculate initial values based on index queried from ownerCells
        owner1 = ownerCells[1]
        owner2 = ownerCells[2]
        phi1 = vals[owner1]
        phi2 = vals[owner2]

        fvals[i] = 2*((phi1*phi2)/(phi1+phi2))
    end
end

# VECTOR INTERPOLATION
interpolate!(psif::FaceVectorField, psi::VectorField) = _interpolate!(psif, psi, psif.mesh)

_interpolate!(psif::FaceVectorField, psi::VectorField, mesh) =
    launch!(interpolate_Vector!, length(psif), psi.x, psi.y, psi.z, psif.x, psif.y, psif.z, mesh.faces)

@kernel function interpolate_Vector!(@Const(xv), @Const(yv), @Const(zv), xf, yf, zf, @Const(faces))
    # Define index for thread
    i = @index(Global)

    @inbounds begin
        # Deconstruct faces to use weight and ownerCells in calculations
        # @synchronize # commented out on 2024/10/24
        weight, ownerCells = faces.weight[i], faces.ownerCells[i]

        # Define indices for initial x and y values from psi struct
        cID1 = ownerCells[1]; cID2 = ownerCells[2]
        x1 = xv[cID1]; x2 = xv[cID2]
        y1 = yv[cID1]; y2 = yv[cID2]
        z1 = zv[cID1]; z2 = zv[cID2]

        # Calculate one minus weight
        one_minus_weight = one(weight) - weight

        # Update psif x and y arrays for interpolation (IMPLEMENT 3D)
        xf[i] = weight*x1 + one_minus_weight*x2 # check weight is used correctly!
        yf[i] = weight*y1 + one_minus_weight*y2 # check weight is used correctly!
        zf[i] = weight*z1 + one_minus_weight*z2 # check weight is used correctly!
    end
end

# GRADIENT INTERPOLATION (from Moukalled book)

function interpolate!(
    gradf::FaceVectorField, grad::Grad, phi
    )
    (; mesh, x, y, z) = gradf
    (; cells, faces) = mesh
    (; values) = phi
    nbfaces = total_boundary_faces(mesh)
    start = nbfaces + 1
    @inbounds for fID ∈ start:length(faces)
        delta, ownerCells, e = faces.delta[fID], faces.ownerCells[fID], faces.e[fID]
        cID1 = ownerCells[1]
        cID2 = ownerCells[2]
        grad1 = grad(cID1)
        grad2 = grad(cID2)

        # get weight for current scheme
        w, df = weight(get_scheme(grad), cells, faces, fID)
        one_minus_weight = one(w) - w
        # calculate interpolated value
        grad_ave = w*grad1 + one_minus_weight*grad2

        # correct interpolation
        grad_corr = grad_ave + ((values[cID2] - values[cID1])/delta - (grad_ave⋅e))*e
        x[fID] = grad_corr[1]
        y[fID] = grad_corr[2]
        z[fID] = grad_corr[3]
    end
end

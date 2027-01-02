# export correct_boundaries!
export interpolate!, interpolate_upwind!, interpolate_harmonic!, interpolate_vanleer!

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

## SCALAR INTERPOLATION

function interpolate!(phif::FaceScalarField, phi::ScalarField, config)
    # Extract values arrays from scalar fields 
    vals = phi.values
    fvals = phif.values

    # Extract faces from mesh
    mesh = phi.mesh
    (; cells, faces) = mesh

    # Launch interpolate kernel
    (; hardware) = config
    (; backend, workgroup) = hardware
    ndrange = length(faces)
    kernel! = _sized(interpolate_Scalar!, backend, workgroup, ndrange)
    kernel!(fvals, vals, cells, faces)
    # # KernelAbstractions.synchronize(backend)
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
        r = gp / dphi - one(gp) # 1 on a linear profile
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

    (; hardware) = config
    (; backend, workgroup) = hardware
    ndrange = length(faces)
    kernel! = _sized(_interpolate_vanleer!, backend, workgroup, ndrange)
    kernel!(fvals, vals, grad, mdotf, faces)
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

    interpolate!(psif, psi, config)

    ∇psi = Grad{Midpoint}(psi)
    green_gauss!(∇psi, psif, config)

    (; xx, xy, xz, yx, yy, yz, zx, zy, zz) = ∇psi.result

    (; hardware) = config
    (; backend, workgroup) = hardware
    ndrange = length(faces)
    kernel! = _sized(_interpolate_vanleer_vector!, backend, workgroup, ndrange)
    kernel!(psif, psi, xx, xy, xz, yx, yy, yz, zx, zy, zz, mdotf, faces)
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

    (; hardware) = config
    (; backend, workgroup) = hardware
    ndrange = length(faces)
    kernel! = _sized(_interpolate_upwind!, backend, workgroup, ndrange)
    kernel!(fvals, vals, mdotf, faces)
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

Internal face values of `phi` convected by the face flux `mdotf` with the face interpolation of the
divergence scheme `scheme`, e.g. `Divergence{LUST}()`, so that `mdotf*phif` is the face flux the
implicit operator `Divergence{LUST}(mdotf, phi)` assembles. `Upwind` and `BoundedUpwind` take the
upwind cell value, `Linear` the linear interpolation, and `LUST` and `LUSTDC` 75% linear and 25% upwind.
Boundary face values are left unchanged. Any other scheme throws an `ArgumentError`; the energy
equation reconstructs K for `LinearUpwind` and `LimitedLinearUpwind` itself, with the gradient of K.
"""
function interpolate!(phif::FaceScalarField, phi::ScalarField, mdotf::FaceScalarField, scheme::Divergence, config)
    # Checked on the host: a throw that names the scheme cannot be compiled into a GPU kernel
    hasmethod(convected_face_value, Tuple{typeof(scheme),Float64,Float64,Float64,Float64}) ||
        throw(ArgumentError(
            "the divergence scheme $(only(typeof(scheme).parameters)) has no face value for the " *
            "kinetic-energy flux of the energy equation: he supports Upwind, BoundedUpwind, LUST, LUSTDC, Linear, " *
            "LinearUpwind and LimitedLinearUpwind (the last two reconstruct K with its gradient in energy!)"))
    (; faces, boundary_cellsID) = phif.mesh
    (; backend, workgroup) = config.hardware
    nbfaces = length(boundary_cellsID)
    kernel! = _sized(_interpolate_convected!, backend, workgroup, length(faces) - nbfaces)
    kernel!(phif.values, phi.values, mdotf.values, scheme, faces, nbfaces)
end

@kernel inbounds=true function _interpolate_convected!(fvals, vals, mdotf, scheme, faces, nbfaces)
    j = @index(Global)
    i = j + nbfaces
    weight, ownerCells = faces.weight[i], faces.ownerCells[i]
    fvals[i] = convected_face_value(scheme, vals[ownerCells[1]], vals[ownerCells[2]], weight, mdotf[i])
end

## UPWIND VECTOR INTERPOLATION

function interpolate_upwind!(phif::FaceVectorField, phi::VectorField, mdotf, config)
    # Extract faces from mesh
    mesh = phif.mesh
    (; cells, faces) = mesh

    (; hardware) = config
    (; backend, workgroup) = hardware
    ndrange = length(faces)
    kernel! = _sized(_interpolate_upwind_vec!, backend, workgroup, ndrange)
    kernel!(phif, phi, mdotf, faces)
    # # KernelAbstractions.synchronize(backend)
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

    # Launch interpolate kernel
    (; hardware) = config
    (; backend, workgroup) = hardware
    ndrange = length(faces)
    kernel! = _sized(interpolate_harmonic_Scalar!, backend, workgroup, ndrange)
    kernel!(fvals, vals, cells, faces)
    # # KernelAbstractions.synchronize(backend)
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
function interpolate!(psif::FaceVectorField, psi::VectorField, config)
    # Extract x, y, z, values from FaceVectorField
    (; mesh) = psif

    #Redefine x, y, z values to be used in kernel
    xf = psif.x
    yf = psif.y
    zf = psif.z

    # Extract x, y, z, values from VectorField
    xv = psi.x
    yv = psi.y
    zv = psi.z

    #Extract faces array from mesh
    faces = mesh.faces

    # Launch interpolate kernel
    # backend = _get_backend(mesh)
    (; hardware) = config
    (; backend, workgroup) = hardware
    ndrange = length(faces)
    kernel! = _sized(interpolate_Vector!, backend, workgroup, ndrange)
    kernel!(xv, yv, zv, xf, yf, zf, faces)
    # # KernelAbstractions.synchronize(backend)
end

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

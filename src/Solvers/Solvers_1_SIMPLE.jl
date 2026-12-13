export simple!

"""
    simple!(model_in, config;
        output=VTK(), pref=nothing, ncorrectors=0, inner_loops=0, progress=true,
        transpose_stress=true, consistent=false)

Incompressible variant of the SIMPLE algorithm to solving coupled momentum and mass conservation equations.

# Input arguments

- `model` reference to a `Physics` model defined by the user.
- `config` Configuration structure defined by the user with solvers, schemes, runtime and hardware structures configuration details.
- `output` select the format used for simulation results from `VTK()` or `OpenFOAM` (default = `VTK()`)
- `pref` Reference pressure value for cases that do not have a pressure defining BC. Incompressible solvers only (default = `nothing`)
- `ncorrectors` number of non-orthogonality correction loops (default = `0`)
- `inner_loops` number to inner loops used in transient solver based on PISO algorithm (default = `0`)
- `transpose_stress` include the explicit viscous stress ∇·(ν_eff dev2((∇U)ᵀ)) in the momentum equation (default = `true`)
- `consistent` use the consistent (SIMPLEC) pressure–velocity coupling (default = `false`). The pressure equation and the velocity and face-flux corrections then use rDt = V/(a_P + Σ a_N), the inverse row sum of the under-relaxed momentum matrix, instead of rD = V/a_P, with the terms (rDt - rD)∇p added to the predicted velocity and face fluxes. rDt does not shrink with the velocity relaxation factor, so the pressure correction is not over-damped and pressure needs little or no under-relaxation; the converged solution is unchanged. Rows with Σ_N a_N + a_P ≤ 10⁻³ a_P keep rD

# Output

This function returns a `NamedTuple` for accessing the residuals (e.g. `residuals.Ux`) with the following entries:

- `Ux` Vector of x-velocity residuals for each iteration.
- `Uy` Vector of y-velocity residuals for each iteration.
- `Uz` Vector of y-velocity residuals for each iteration.
- `p` Vector of pressure residuals for each iteration.

"""
function simple!(
    model, config;
    output=VTK(), pref=nothing, ncorrectors=0, inner_loops=0, progress=true,
    petsc_options="", restart=nothing, transpose_stress=true, consistent=false
    )
    check_distributed_support(:SIMPLE, model)
    reject_crank_nicolson(config.schemes, "simple!",
        "a steady solver has no time levels; use SteadyState")

    residuals = with_clock(_get_float(model.domain)) do
        setup_incompressible_solvers(
            SIMPLE, model, config;
            output=output,
            pref=pref,
            ncorrectors=ncorrectors,
            inner_loops=inner_loops, progress=progress,
            petsc_options=petsc_options,
            restart=restart,
            transpose_stress=transpose_stress,
            consistent=consistent
            )
    end

    return residuals
end

# Setup for all incompressible algorithms
function setup_incompressible_solvers(
    solver_variant, model, config;
    output=VTK(), pref=nothing, ncorrectors=0, inner_loops=0, progress=true,
    petsc_options="", restart=nothing, transpose_stress=true, consistent=false
    )

    (; solvers, schemes, runtime, hardware, boundaries) = config

    @info "Extracting configuration and input fields..."

    (; U, p, Uf, pf) = model.momentum
    mesh = model.domain

    @info "Pre-allocating fields..."

    bindings = Bindings(; mesh, schemes, boundaries, fields=(; U, p))
    ∇p = bind!(bindings, grad(p; buffer=pf))
    mdotf = FaceScalarField(mesh)
    rDf = FaceScalarField(mesh)
    initialise!(rDf, 1.0)
    nueff = FaceScalarField(mesh)
    divHv = ScalarField(mesh)

    gradU = bind!(bindings, grad(U; buffer=Uf)) # also feeds the LinearUpwind face reconstruction

    @info "Defining models..."

    U_eqn = Equation(
        Time(U) + Divergence(mdotf, U) - _viscous_stress(nueff, U, cell_nueff(model.fluid.nu, model.turbulence), transpose_stress) == 0;
        name=:U, mesh, bcs=boundaries.U, schemes=schemes.U, solver=solvers.U, runtime,
        bindings, petsc_options)
    p_eqn = Equation(
        -Laplacian(rDf, p) == -Source(divHv);
        name=:p, mesh, bcs=boundaries.p, schemes=schemes.p, solver=solvers.p, runtime,
        relaxation=Explicit(), correctors=ncorrectors, grad=∇p, petsc_options)

    @info "Initialising turbulence model..."
    turbulenceModel, config = initialise(model.turbulence, model, mdotf, p_eqn.eqn, config)

    # only SIMPLE takes `consistent`, only PISO `inner_loops`
    variant_kwargs = solver_variant === SIMPLE ? (; consistent) : (; inner_loops)
    residuals = solver_variant(
        model, turbulenceModel, ∇p, U_eqn, p_eqn, config; gradU, fields=(; mdotf, nueff, rDf, divHv),
        output, pref, progress, restart, transpose_stress, variant_kwargs...)

    return residuals
end # end function

function SIMPLE(
    model, turbulenceModel, ∇p, U_eqn, p_eqn, config; gradU, fields,
    output=VTK(), pref=nothing, progress=true, restart=nothing, transpose_stress=true, consistent=false
    )

    # Extract model variables and configuration
    (; U, p, Uf, pf) = model.momentum
    (; nu) = model.fluid
    mesh = model.domain
    (; solvers, schemes, runtime, hardware, boundaries, postprocess) = config
    check_steady_runtime(model, runtime)
    (; iterations, write_interval,dt) = runtime
    (; backend) = hardware

    distributed = is_distributed_mesh(mesh)
    is3d = _base_mesh(mesh) isa Mesh3

    dt_host = host_dt(runtime, _get_float(mesh))

    postprocess = convert_time_to_iterations(postprocess,model,dt_host,iterations)
    (; mdotf, nueff, rDf, divHv) = fields

    # a negative write_interval writes nothing, so the writer (host mesh copy, VTK strings) is never built
    outputWriter = signbit(write_interval) ? nothing : initialise_writer(output, model.domain)
    attach_state!(outputWriter, mdotf, config.runtime.dt)

    @info "Allocating working memory..."

    # Define aux fields
    gradUT = T(gradU)
    S = StrainRate(gradU, gradUT, U, Uf)

    Hv = VectorField(mesh)
    rD = ScalarField(mesh)
    rDt = consistent ? ScalarField(mesh) : rD # consistent coupling coefficient (aliases rD if off)
    Uface = FaceView(U; mesh, bcs=boundaries.U, buffer=Uf)
    Hvface = FaceView(Hv; mesh, bcs=boundaries.U, buffer=Uf) # reuses Uf
    pface = FaceView(p; mesh, bcs=boundaries.p, buffer=pf)
    div_Hv = Div(mdotf; mesh, result=divHv)

    TF = _get_float(mesh)

    # Pre-allocate vectors to hold residuals
    R_ux = zeros(TF, iterations)
    R_uy = zeros(TF, iterations)
    R_uz = zeros(TF, iterations)
    R_p = zeros(TF, iterations)

    # Initial calculations
    time = zero(TF) # assuming time=0
    clock = ∇p.clock
    clock.time = time
    start, _ = restart_fields!(mesh, model, restart, config)
    sync!(U, mesh, config); sync!(p, mesh, config) # prime ghosts (no-op serial)
    flux!(mdotf, Uface)
    continue_flux!(mdotf, model.momentum, mesh, restart)
    restart_flux!(mesh, mdotf, restart, config)
    grad!(∇p)
    grad!(gradU) # for the stress term of the first iteration

    transpose_stress && prime_face_nut!(model, boundaries, config)
    update_nueff!(nueff, nu, model.turbulence)

    @info "Starting SIMPLE loops..."

    bar = _progress_bar(iterations, progress && !distributed)


    for iteration ∈ start+1:iterations
        time = iteration
        clock.time = time

        rx, ry, rz = map(s -> s.initial_residual, solve!(U_eqn, -∇p))

        # Pressure correction
        H!(Hv, rD, U_eqn.eqn)
        consistent && consistent_inverse_diagonal!(rDt, rD, U_eqn.eqn, config)
        interpolate!(rDf, rDt)
        correct_interpolation_periodic(rDf, rDt, boundaries.U, config)

        flux!(mdotf, Hvface)
        if consistent # face and cell parts, after the fluxes were built from H/a_P
            interpolate!(pface)
            consistent_flux!(mdotf, nothing, rDt, rD, p, pf, config)
            consistent_H!(Hv, rDt, rD, ∇p, config)
        end
        div!(div_Hv)

        rp = solve!(p_eqn; reference=pref).initial_residual

        # Flux correction must use the unrelaxed pressure solution so that the
        # pressure equation removes the full predicted continuity error. Pressure
        # relaxation applies only to the momentum/velocity correction.
        correct_mass_flux!(
            mdotf, p_eqn.eqn, config;
            previous=boundary_reference(p_eqn), time=time,
            nonorthogonal=p_eqn.correction)

        relax!(p_eqn)
        grad!(∇p)
        correct_velocity!(U, Hv, ∇p, rDt)

        turbulence!(turbulenceModel, model, S, p_eqn.presolve, time, config) # pre-solve copy: scratch after relax!
        update_nueff!(nueff, nu, model.turbulence)

        R_ux[iteration] = rx
        R_uy[iteration] = ry
        R_uz[iteration] = rz
        R_p[iteration] = rp

        Uz_convergence = is3d ? rz <= solvers.U.convergence : true

        if (R_ux[iteration] <= solvers.U.convergence &&
            R_uy[iteration] <= solvers.U.convergence &&
            Uz_convergence &&
            R_p[iteration] <= solvers.p.convergence &&
            turbulenceModel.state.converged)

            if !isnothing(bar)
                bar.n = iteration
                finish!(bar)
            end
            is_report_rank(mesh) && @info "Simulation converged in $iteration iterations!"
            if !signbit(write_interval)
                outputWriter === nothing || save_output(model, outputWriter, iteration, time, config)
                save_postprocessing(postprocess,iteration,time,mesh,outputWriter,config.boundaries)
            end
            break
        end

        isnothing(bar) || ProgressMeter.next!(
            bar, showvalues = [
                (:iter,iteration),
                (:Ux, R_ux[iteration]),
                (:Uy, R_uy[iteration]),
                (:Uz, R_uz[iteration]),
                (:p, R_p[iteration]),
                turbulenceModel.state.residuals...
                ]
            )

        runtime_postprocessing!(postprocess,iteration,iterations,S,time,config)

        if iteration%write_interval + signbit(write_interval) == 0
            outputWriter === nothing || save_output(model, outputWriter, iteration, time, config)
            save_postprocessing(postprocess,iteration,time,mesh,outputWriter,config.boundaries)
        end

    end # end for loop

    store_flux!(model.momentum, mdotf)
    return (Ux=R_ux, Uy=R_uy, Uz=R_uz, p=R_p)
end

### TEMP LOCATION FOR PROTOTYPING

function correct_mass_flux!(
    mdotf, p_eqn, config; previous, time=nothing, nonorthogonal=nothing)
    # sngrad = FaceScalarField(mesh)
    (; backend, workgroup) = config.hardware

    p = p_eqn.model.terms[1].phi
    (; faces, cells, boundary_cellsID) = p.mesh

    n_faces = length(faces)
    n_bfaces = length(boundary_cellsID)
    n_ifaces = n_faces - n_bfaces

    # The face flux of the Laplacian term only: in the compressible solvers the matrix also
    # holds the pressure-convection coefficients, which the solvers add to mdotf themselves
    pterm = laplacian_term(p_eqn.model.terms)
    launch!(_correct_mass_flux!, n_ifaces,
        mdotf, p, pterm.flux, pterm.sign, p.mesh.face_gDiff, faces, n_bfaces)

    correct_nonorthogonal_mass_flux!(mdotf, nonorthogonal, config)

    p_BCs = config.boundaries.p
    for BC ∈ p_BCs
        correct_mass_periodic(BC, mdotf, p, pterm, cells, faces, backend, workgroup)
        KernelAbstractions.synchronize(backend)
    end

    correct_boundary_mass_flux!(
        mdotf, p_eqn, p_BCs, config.boundaries.U, previous, time, config)
end

correct_nonorthogonal_mass_flux!(mdotf, ::Nothing, config) = nothing

function correct_nonorthogonal_mass_flux!(mdotf, correction, config)
    n_bfaces = length(correction.mesh.boundary_cellsID)
    launch!(_correct_nonorthogonal_mass_flux!, length(correction.mesh.faces) - n_bfaces,
        mdotf, correction, n_bfaces)
end

@kernel function _correct_nonorthogonal_mass_flux!(mdotf, correction, n_bfaces)
    i = @index(Global)
    fID = i + n_bfaces
    @inbounds mdotf[fID] -= correction[fID]
end

@kernel function _correct_mass_flux!(mdotf, p, rhorDf, psign, face_gDiff, faces, n_bfaces)
    i = @index(Global)
    fID = i + n_bfaces

    @inbounds begin
        cID1, cID2 = faces.ownerCells[fID]
        # Laplacian face coefficient, as assembled by the Laplacian{Linear} scheme
        aN = psign*rhorDf[fID]*face_gDiff[fID]
        mdotf[fID] += aN*(p[cID2] - p[cID1]) # positive because pressure eqn has negative sign
    end
end

### Correct mass flux at periodic boundaries

correct_mass_periodic(arg...) = nothing

# The face coefficient of the PeriodicParent Laplacian, not the matrix entry: the entry also sums an
# interior face to the same partner cell and, when compressible, the pressure-convection coefficients
# backend and workgroup unused: the multiphase solver still passes them
function correct_mass_periodic(
    BC::PeriodicParent, mdotf, p, pterm, cells, faces, backend, workgroup)
    (; IDs_range, value) = BC
    (; face_map, transform) = value
    launch!(_correct_mass_periodic, length(IDs_range),
        mdotf, p, pterm.flux, pterm.sign, cells, faces, IDs_range, face_map, transform.distance)
end

@kernel function _correct_mass_periodic(
    mdotf, p, rhorDf, psign, cells, faces, IDs_range, face_map, distance)
    i = @index(Global)
    fID = IDs_range[i]
    pfID = face_map[i]

    cID1 = faces.ownerCells[fID][1]
    cID2 = faces.ownerCells[pfID][1]
    Ef_mag, Δ = periodic_face_distance(faces, cells, fID, cID1, cID2, distance)
    aN = psign*(rhorDf[fID]*Ef_mag)/Δ
    mdotf[fID] += aN*(p[cID2] - p[cID1])
    mdotf[pfID] = -mdotf[fID]
end

# |E_f| and the cell distance Δ of a periodic face pair, as in the PeriodicParent Laplacian
@inline function periodic_face_distance(faces, cells, fID, cID, pcID, distance)
    Sf = faces.area[fID]*faces.normal[fID]
    e = faces.e[fID]
    Ef = ((Sf⋅Sf)/(Sf⋅e))*e
    norm(Ef), norm((cells.centre[pcID] - distance) - cells.centre[cID])
end

### Correct interpolation at periodic boundaries

function correct_interpolation_periodic(phif, phi, BCs, config)
    (; backend) = config.hardware

    for BC ∈ BCs
        _correct_interpolation_periodic_dispatch(BC, phif, phi)
        KernelAbstractions.synchronize(backend)
    end

end

_correct_interpolation_periodic_dispatch(arg...) = nothing

function _correct_interpolation_periodic_dispatch(BC::PeriodicParent, phif, phi)
    (; cells, faces) = phi.mesh
    (; IDs_range, value) = BC
    (; face_map, transform) = value
    launch!(_correct_interpolation_periodic, length(IDs_range),
        phif, phi, cells, faces, IDs_range, face_map, transform)
end

@kernel function _correct_interpolation_periodic(phif, phi, cells, faces, IDs_range, face_map, transform)
    i = @index(Global)
    fID = IDs_range[i]
    pfID = face_map[i]

    face = faces[fID]
    pface = faces[pfID]
    cID = face.ownerCells[1]
    pcID = pface.ownerCells[1]

    phi1 = phi[cID]
    phi2 = phi[pcID]

    w = pface.delta/(face.delta + pface.delta)
    one_w = one(w) - w

    phifi =  w*phi1 + one_w*phi2
    phif[fID] = phifi
    phif[pfID] = phifi
end

### Correct mass flux at pressure boundaries

# the Laplacian term by type (its face flux rhorDf is needed), whatever the term order
laplacian_term(terms::Tuple) = _laplacian_term(terms...)
_laplacian_term(t::Operator{<:Any,<:Any,<:Any,<:Laplacian}, rest...) = t
_laplacian_term(t, rest...) = _laplacian_term(rest...)
_laplacian_term() = error("correct_mass_flux!: no Laplacian term found in the pressure equation")

function correct_boundary_mass_flux!(
    mdotf, p_eqn, p_BCs, U_BCs, previous, time, config)
    pterm = laplacian_term(p_eqn.model.terms)
    p = pterm.phi
    pflux = pterm.flux
    psign = pterm.sign

    (; faces, boundary_cellsID) = p.mesh
    launch!(_correct_boundary_mass_flux!, length(boundary_cellsID),
        p_BCs, U_BCs, mdotf, p, previous, pflux, psign,
        faces, boundary_cellsID, time)
end

@kernel function _correct_boundary_mass_flux!(
    p_BCs, U_BCs, mdotf, p, previous, pflux, psign,
    faces, boundary_cellsID, time)
    fID = @index(Global)

    @inbounds begin
        correct_boundary_mass_flux_dispatch!(
            p_BCs, U_BCs, mdotf, p, previous, pflux, psign,
            faces, boundary_cellsID, time, fID)
    end
end

@generated function correct_boundary_mass_flux_dispatch!(
    p_BCs, U_BCs, mdotf, p, previous, pflux, psign,
    faces, boundary_cellsID, time, fID)

    calls = Expr(:block)
    for bci ∈ 1:length(p_BCs.parameters)
        push!(calls.args, quote
            BC = p_BCs[$bci]
            (; start, stop) = BC.IDs_range
            if start <= fID <= stop
                i = fID - start + 1
                correct_boundary_mass_flux_bc!(
                    BC, U_BCs, mdotf, p, previous, pflux, psign, faces,
                    boundary_cellsID, time, i, fID)
                return nothing
            end
        end)
    end

    return calls
end

@inline correct_boundary_mass_flux_bc!(
    BC, U_BCs, mdotf, p, previous, pflux, psign, faces,
    boundary_cellsID, time, i, fID) = nothing

@inline function correct_boundary_mass_flux_bc!(
    BC::Dirichlet, U_BCs, mdotf, p, previous, pflux, psign, faces,
    boundary_cellsID, time, i, fID)
    @inbounds begin
        face = faces[fID]
        cID = boundary_cellsID[fID]
        (; area, delta) = face
        flux = pflux[fID] * area / delta
        ap = psign * (-flux)
        mdotf[fID] += ap * (p[cID] - BC.value)
    end
    nothing
end

@inline function correct_boundary_mass_flux_bc!(
    BC::DirichletFunction, U_BCs, mdotf, p, previous, pflux, psign, faces,
    boundary_cellsID, time, i, fID)
    @inbounds begin
        face = faces[fID]
        cID = boundary_cellsID[fID]
        (; area, delta, centre) = face
        flux = pflux[fID] * area / delta
        ap = psign * (-flux)
        value = BC.value(centre, time, i)
        mdotf[fID] += ap * (p[cID] - value)
    end
    nothing
end

@inline function correct_boundary_mass_flux_bc!(
    BC::Neumann, U_BCs, mdotf, p, previous, pflux, psign, faces,
    boundary_cellsID, time, i, fID)
    @inbounds begin
        face = faces[fID]
        mdotf[fID] -= pflux[fID] * face.area * BC.value
    end
    nothing
end

@inline function correct_boundary_mass_flux_bc!(
    BC::NeumannFunction, U_BCs, mdotf, p, previous, pflux, psign, faces,
    boundary_cellsID, time, i, fID)
    @inbounds begin
        face = faces[fID]
        mdotf[fID] -= pflux[fID] * face.area * BC.value(face.centre, time, i)
    end
    nothing
end

@inline function correct_boundary_mass_flux_bc!(
    BC::Extrapolated, U_BCs, mdotf, p, previous, pflux, psign, faces,
    boundary_cellsID, time, i, fID)
    correct_extrapolated_mass_flux_dispatch!(
        U_BCs, BC.ID, mdotf, p, previous, pflux, psign, faces,
        boundary_cellsID, fID)
end

# Only pressure-adjustable velocity patches receive the deferred flux correction.
@generated function correct_extrapolated_mass_flux_dispatch!(
    U_BCs, patch_ID, mdotf, p, previous, pflux, psign, faces,
    boundary_cellsID, fID)

    calls = Expr(:block)
    for bci ∈ 1:length(U_BCs.parameters)
        push!(calls.args, quote
            U_BC = U_BCs[$bci]
            if U_BC.ID == patch_ID
                correct_extrapolated_mass_flux_bc!(
                    U_BC, mdotf, p, previous, pflux, psign,
                    faces, boundary_cellsID, fID)
                return nothing
            end
        end)
    end
    push!(calls.args, :(return nothing))
    return calls
end

@inline correct_extrapolated_mass_flux_bc!(
    U_BC, mdotf, p, previous, pflux, psign, faces,
    boundary_cellsID, fID) = nothing

@inline function correct_extrapolated_mass_flux_bc!(
    U_BC::AbstractNeumann, mdotf, p, previous, pflux, psign, faces,
    boundary_cellsID, fID)
    @inbounds begin
        face = faces[fID]
        cID = boundary_cellsID[fID]
        flux = pflux[fID] * face.area / face.delta
        ap = psign * (-flux)
        mdotf[fID] += ap * (p[cID] - previous[cID])
    end
    nothing
end

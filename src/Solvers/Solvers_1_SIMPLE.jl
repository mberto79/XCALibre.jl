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

    residuals = setup_incompressible_solvers(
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

    ∇p = Grad{schemes.p.gradient}(p)
    mdotf = FaceScalarField(mesh, store_mesh=false)
    rDf = FaceScalarField(mesh, store_mesh=false)
    initialise!(rDf, 1.0)
    nueff = FaceScalarField(mesh, store_mesh=false)
    divHv = ScalarField(mesh)
    divτT = VectorField(mesh) # ∇·(ν_eff dev2((∇U)ᵀ)), stays zero if transpose_stress=false

    gradU = Grad{schemes.U.gradient}(U) # also feeds the LinearUpwind face reconstruction

    @info "Defining models..."

    U_eqn = (
        Time{schemes.U.time}(U)
        + Divergence{schemes.U.divergence}(mdotf, U, gradU.result)
        - Laplacian{schemes.U.laplacian}(nueff, U)
        ==
        - Source(∇p.result)
        + Source(divτT)
    ) → VectorEquation(U, boundaries.U)

    p_eqn = (
        - Laplacian{schemes.p.laplacian}(rDf, p) == - Source(divHv)
    ) → ScalarEquation(p, boundaries.p)

    # distributed solves use PETSc PCs; Krylov preconditioner/workspace setup is serial-only.
    # mesh is concrete here so the branch is resolved at compile time (zero serial cost).
    if !is_distributed_mesh(mesh)
        @info "Initialising preconditioners..."
        @reset U_eqn.preconditioner = set_preconditioner(solvers.U, U_eqn)
        @reset p_eqn.preconditioner = set_preconditioner(solvers.p, p_eqn)

        @info "Pre-allocating solvers..."
        @reset U_eqn.solver = _workspace(solvers.U, U_eqn, XDir())
        @reset p_eqn.solver = _workspace(solvers.p, p_eqn)
    end

    @info "Initialising turbulence model..."
    turbulenceModel, config = initialise(model.turbulence, model, mdotf, p_eqn, config)

    # wrap eqns for the linear-solve seam: identity serial, DistributedEqn on a DistributedMesh
    U_eqn = wrap_eqn(U_eqn, mesh, solvers.U, config; petsc_options, label="U")
    p_eqn = wrap_eqn(p_eqn, mesh, solvers.p, config; petsc_options, label="p")

    # only SIMPLE takes `consistent`; PISO shares this setup and has no such keyword
    consistent_kwarg = solver_variant === SIMPLE ? (; consistent) : (;)
    residuals  = solver_variant(
        model, turbulenceModel, ∇p, U_eqn, p_eqn, config; gradU=gradU,
        output=output,
        pref=pref,
        ncorrectors=ncorrectors,
        inner_loops=inner_loops, progress=progress,
        restart=restart,
        transpose_stress=transpose_stress,
        consistent_kwarg...)

    return residuals
end # end function

function SIMPLE(
    model, turbulenceModel, ∇p, U_eqn, p_eqn, config;
    output=VTK(), pref=nothing, ncorrectors=0, inner_loops=0, progress=true, restart=nothing,
    gradU=Grad{config.schemes.U.gradient}(model.momentum.U),
    transpose_stress=true, consistent=false
    )

    # Extract model variables and configuration
    (; U, p, Uf, pf) = model.momentum
    (; nu) = model.fluid
    mesh = model.domain
    (; solvers, schemes, runtime, hardware, boundaries, postprocess) = config
    check_steady_runtime(model, runtime)
    (; iterations, write_interval,dt) = runtime
    (; backend) = hardware

    # wrapped eqns solve through the seam (serial identity / DistributedEqn); the raw eqns
    # are assembled/discretised in-place below. distributed skips ProgressMeter.
    U_deqn, p_deqn = U_eqn, p_eqn
    U_eqn, p_eqn = unwrap_eqn(U_eqn), unwrap_eqn(p_eqn)
    distributed = is_distributed_mesh(mesh)
    is3d = _base_mesh(mesh) isa Mesh3

    dt_host = host_dt(runtime, _get_float(mesh))

    postprocess = convert_time_to_iterations(postprocess,model,dt_host,iterations)
    mdotf = get_flux(U_eqn, 2)
    nueff = get_flux(U_eqn, 3)
    rDf = get_flux(p_eqn, 1)
    divHv = get_source(p_eqn, 1)
    divτT = get_source(U_eqn, 2)

    # a negative write_interval writes nothing, so the writer (host mesh copy, VTK strings) is never built
    outputWriter = signbit(write_interval) ? nothing : initialise_writer(output, model.domain)
    attach_state!(outputWriter, mdotf, config.runtime.dt)

    @info "Allocating working memory..."

    # Define aux fields
    gradUT = T(gradU)
    S = StrainRate(gradU, gradUT, U, Uf)

    n_cells = length(mesh.cells)
    Hv = VectorField(mesh)
    rD = ScalarField(mesh)
    rDt = consistent ? ScalarField(mesh) : rD # consistent coupling coefficient (aliases rD if off)
    rf = consistent ? FaceScalarField(mesh) : nothing
    nonorthogonal_flux = ncorrectors > 0 ? FaceScalarField(mesh) : nothing

    # Pre-allocate auxiliary variables
    TF = _get_float(mesh)
    prev = KernelAbstractions.zeros(backend, TF, n_cells)
    p_boundary_reference = similar(prev)

    # Pre-allocate vectors to hold residuals
    R_ux = zeros(TF, iterations)
    R_uy = zeros(TF, iterations)
    R_uz = zeros(TF, iterations)
    R_p = zeros(TF, iterations)

    # Initial calculations
    time = zero(TF) # assuming time=0
    start, _ = restart_fields!(mesh, model, restart, config)
    sync!(U, mesh, config); sync!(p, mesh, config) # prime ghosts (no-op serial)
    interpolate!(Uf, U, config)
    correct_boundaries!(Uf, U, boundaries.U, time, config)
    flux!(mdotf, Uf, config)
    continue_flux!(mdotf, model.momentum, mesh, restart)
    restart_flux!(mesh, mdotf, restart, config)
    grad!(∇p, pf, p, boundaries.p, time, config)
    limit_gradient!(schemes.p.limiter, ∇p, p, config)
    grad!(gradU, Uf, U, boundaries.U, time, config) # for the stress term of the first iteration
    limit_gradient!(schemes.U.limiter, gradU, U, config)

    transpose_stress && prime_face_nut!(model, boundaries, config)
    update_nueff!(nueff, nu, model.turbulence, config)
    nueffc = cell_nueff(nu, model.turbulence) # cell ν_eff for the transpose stress

    @info "Starting SIMPLE loops..."

    bar = _progress_bar(iterations, progress && !distributed)

    xdir, ydir, zdir = XDir(), YDir(), ZDir()

    for iteration ∈ start+1:iterations
        time = iteration

        # gradU and nueff of the current velocity (updated by turbulence! below)
        transpose_stress && transpose_stress!(
            divτT, nueff, gradU, boundaries.U, time, config; cell_mueff=nueffc)

        rx, ry, rz = solve_equation!(U_deqn, U, boundaries.U, solvers.U, xdir, ydir, zdir, config)

        # Pressure correction
        inverse_diagonal!(rD, U_eqn, config; halo=false)
        remove_pressure_source!(U_eqn, ∇p, config)
        H!(Hv, U, U_eqn, config; halo=false)
        sync!((rD, Hv), mesh, config) # one exchange for both (no-op serial)
        consistent && consistent_inverse_diagonal!(rDt, rD, U_eqn, config)
        interpolate!(rDf, rDt, config)
        correct_interpolation_periodic(rDf, rDt, boundaries.U, config)

        # Interpolate faces
        interpolate!(Uf, Hv, config) # Careful: reusing Uf for interpolation
        correct_boundaries!(Uf, Hv, boundaries.U, time, config)

        # old approach
        # div!(divHv, Uf, config)

        # new approach
        flux!(mdotf, Uf, config)
        if consistent # face and cell parts, after the fluxes were built from H/a_P
            interpolate!(pf, p, config)
            correct_boundaries!(pf, p, boundaries.p, time, config)
            consistent_flux!(mdotf, rf, rDf, rD, p, pf, ∇p, boundaries, ncorrectors > 0, config)
            consistent_H!(Hv, rDt, rD, ∇p, config)
        end
        div!(divHv, mdotf, config)

        # Pressure calculations
        pv = p.values
        xcal_foreach(prev, config) do i
            prev[i] = p_boundary_reference[i] = pv[i]
        end
        if ncorrectors == 0
            rp = solve_equation!(p_deqn, p, boundaries.p, solvers.p, config; ref=pref)
        end

        # Every pressure solve carries the explicit non-orthogonal source (see CSIMPLE)
        for i ∈ 1:nonorthogonal_solves(ncorrectors)
            grad!(∇p, pf, p, boundaries.p, time, config)
            limit_gradient!(schemes.p.limiter, ∇p, p, config)
            @. p_boundary_reference = p.values
            discretise!(p_eqn, p, config)
            apply_boundary_conditions!(p_eqn, boundaries.p, nothing, time, config)
            setReference!(p_deqn, pref, 1, config)
            nonorthogonal_face_correction(
                p_eqn, ∇p, rDf, config; correction=nonorthogonal_flux)
            distributed || update_preconditioner!(p_eqn.preconditioner, p.mesh, config)
            rp = solve_system!(p_deqn, solvers.p, p, nothing, config)
        end

        # Flux correction must use the unrelaxed pressure solution so that the
        # pressure equation removes the full predicted continuity error. Pressure
        # relaxation applies only to the momentum/velocity correction.
        correct_mass_flux!(
            mdotf, p_eqn, config;
            previous=p_boundary_reference, time=time,
            nonorthogonal=nonorthogonal_flux)

        explicit_relaxation!(p, prev, solvers.p.relax, config)
        grad!(∇p, pf, p, boundaries.p, time, config)
        limit_gradient!(schemes.p.limiter, ∇p, p, config)
        correct_velocity!(U, Hv, ∇p, rDt, config)

        turbulence!(turbulenceModel, model, S, prev, time, config)
        update_nueff!(nueff, nu, model.turbulence, config)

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

# Floor on the projection of dPN onto the face normal. Past it the correction is clamped
# and stops complementing the unclamped implicit coefficient in Discretise_1_schemes.jl,
# trading the exact face gradient for a bounded explicit source.
const MIN_PROJECTED_DELTA_RATIO = 0.05

# Number of corrected pressure solves for `ncorrectors` non-orthogonal correctors: none when the
# correction is off, otherwise ncorrectors + 1, each with the explicit non-orthogonal source.
nonorthogonal_solves(ncorrectors) = ncorrectors > 0 ? ncorrectors + 1 : 0

@inline store_face_correction!(::Nothing, fID, value) = nothing

@inline function store_face_correction!(correction, fID, value)
    @inbounds correction[fID] = value
    nothing
end

function nonorthogonal_face_correction(eqn, grad, flux, config; correction=nothing)
    mesh = grad.mesh
    (; faces, cells, cell_faces, cell_nsign) = mesh

    (; hardware) = config
    (; backend, workgroup) = hardware

    (; b) = eqn.equation

    # each cell sums the corrections of its internal faces (no atomics): the sum is the same
    # whatever the thread count, and each face's correction is evaluated alike from both cells
    ndrange = length(cells)
    kernel! = _sized(_nonorthogonal_face_correction, backend, workgroup, ndrange)
    kernel!(b, correction, grad, flux, faces, cells, cell_faces, cell_nsign)
end

# explicit non-orthogonal part of the Laplacian flux of an interior face: coefficient·A·(∇φ)_f⋅(n - d/(n⋅d))
@inline function nonorthogonal_face_flux(face, cells, grad, coefficient)
    (; ownerCells, area, normal, weight) = face
    cID1, cID2 = ownerCells
    gradi = weight*grad[cID1] + (one(weight) - weight)*grad[cID2]
    dPN = cells[cID2].centre - cells[cID1].centre
    projected_delta = max(dPN⋅normal, oftype(area, MIN_PROJECTED_DELTA_RATIO)*norm(dPN))
    coefficient*area*(gradi⋅(normal - dPN/projected_delta))
end

@kernel function _nonorthogonal_face_correction(
    b, correction, grad, flux, faces, cells, cell_faces, cell_nsign)
    i = @index(Global)
    @inbounds begin
        source = zero(eltype(b))
        for fi ∈ cells.faces_range[i]
            fID = cell_faces[fi]
            face = faces[fID]
            face_correction = nonorthogonal_face_flux(face, cells, grad, flux[fID])

            if face.ownerCells[1] == i
                store_face_correction!(correction, fID, face_correction)
                source += face_correction
            else
                source -= face_correction
            end
        end
        b[i] += source
    end
end

### TEMP LOCATION FOR PROTOTYPING

function correct_mass_flux!(
    mdotf, p_eqn, config; previous, time=nothing, nonorthogonal=nothing)
    # sngrad = FaceScalarField(mesh)
    (; hardware) = config
    (; backend, workgroup) = hardware

    p = p_eqn.model.terms[1].phi
    (; faces, cells, boundary_cellsID) = p.mesh

    n_faces = length(faces)
    n_bfaces = length(boundary_cellsID)
    n_ifaces = n_faces - n_bfaces

    # The face flux of the Laplacian term only: in the compressible solvers the matrix also
    # holds the pressure-convection coefficients, which the solvers add to mdotf themselves
    pterm = p_eqn.model.terms[laplacian_term_index(p_eqn.model.terms)]
    ndrange = n_ifaces
    kernel! = _sized(_correct_mass_flux!, backend, workgroup, ndrange)
    kernel!(mdotf, p, pterm.flux, pterm.sign, p.mesh.face_gDiff, faces, n_bfaces)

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
    (; backend, workgroup) = config.hardware
    n_bfaces = length(correction.mesh.boundary_cellsID)
    ndrange = length(correction.mesh.faces) - n_bfaces
    kernel! = _sized(_correct_nonorthogonal_mass_flux!, backend, workgroup, ndrange)
    kernel!(mdotf, correction, n_bfaces)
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

# The face coefficient of the PeriodicParent Laplacian, not the matrix entry: where the periodic
# partner cell is also an interior neighbour (two cells across) the entry sums both faces, and in
# the compressible solvers it also holds the pressure-convection coefficients
function correct_mass_periodic(
    BC::PeriodicParent, mdotf, p, pterm, cells, faces, backend, workgroup)
    (; IDs_range, value) = BC
    (; face_map, transform) = value
    ndrange = length(IDs_range)
    kernel! = _correct_mass_periodic(backend)
    kernel!(mdotf, p, pterm.flux, pterm.sign, cells, faces, IDs_range, face_map,
        transform.distance; _dynamic_setup(backend, workgroup, ndrange)...)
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
    (; hardware) = config
    (; backend, workgroup) = hardware

    for BC ∈ BCs
        _correct_interpolation_periodic_dispatch(BC, phif, phi, backend, workgroup)
        KernelAbstractions.synchronize(backend)
    end

end

_correct_interpolation_periodic_dispatch(arg...) = nothing

function _correct_interpolation_periodic_dispatch(
    BC::PeriodicParent, phif, phi, backend, workgroup)
    (; cells, faces) = phi.mesh
    (; IDs_range, value) = BC
    (; face_map, transform) = value
    ndrange = length(IDs_range)
    kernel! = _correct_interpolation_periodic(backend)
    kernel!(phif, phi, cells, faces, IDs_range, face_map, transform;
        _dynamic_setup(backend, workgroup, ndrange)...)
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

# Compile-time lookup of the Laplacian term by type (its face flux rhorDf is needed), so
# correct_mass_flux! is independent of term ordering (the transient p_eqn has Time first).
@generated function laplacian_term_index(terms)
    for (i, Op) ∈ enumerate(terms.parameters)
        Op <: Operator && Op.parameters[4] <: Laplacian && return :($i)
    end
    error("correct_mass_flux!: no Laplacian term found in the pressure equation")
end

function correct_boundary_mass_flux!(
    mdotf, p_eqn, p_BCs, U_BCs, previous, time, config)
    (; hardware) = config
    (; backend, workgroup) = hardware

    terms = p_eqn.model.terms
    pterm = terms[laplacian_term_index(terms)]
    p = pterm.phi
    pflux = pterm.flux
    psign = pterm.sign

    (; faces, boundary_cellsID) = p.mesh
    ndrange = length(boundary_cellsID)
    kernel! = _sized(_correct_boundary_mass_flux!, backend, workgroup, ndrange)
    kernel!(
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

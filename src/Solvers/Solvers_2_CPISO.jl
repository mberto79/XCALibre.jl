export cpiso!

"""
    cpiso!(model, config;
        output=VTK(), pref=nothing, ncorrectors=0, inner_loops=0, progress=true)

Compressible and transient variant of the PISO algorithm with a sensible enthalpy transport equation for the energy.

# Input arguments

- `model` reference to a `Physics` model defined by the user.
- `config` Configuration structure defined by the user with solvers, schemes, runtime and hardware structures configuration details.
- `output` select the format used for simulation results from `VTK()` or `OpenFOAM` (default = `VTK()`)
- `pref` Reference pressure value for cases that do not have a pressure defining BC. Incompressible solvers only (default = `nothing`)
- `ncorrectors` number of non-orthogonality correction loops (default = `0`)
- `inner_loops` number to inner loops used in transient solver based on PISO algorithm (default = `0`)
- `outer_loops` passes over momentum, energy and pressure per time step, so that the density of
  the time terms matches the state equation at the new time level (default = `1`)
- `transpose_stress` include the explicit viscous stress ∇·(μ_eff dev2((∇U)ᵀ)) in the momentum equation (default = `true`)

# Output

- `Ux` Vector of x-velocity residuals for each iteration.
- `Uy` Vector of y-velocity residuals for each iteration.
- `Uz` Vector of y-velocity residuals for each iteration.
- `p` Vector of pressure residuals for each iteration.
"""
function cpiso!(
    model, config;
    output=VTK(), pref=nothing, ncorrectors=0, inner_loops=2, outer_loops=1, progress=true,
    transpose_stress=true)
    check_distributed_support(:CPISO, model)
    check_time_schemes(config.schemes)
    outer_loops > 1 && (config = hold_old_levels(config))

    residuals = setup_unsteady_compressible_solvers(
        CPISO, model, config;
        output=output,
        pref=pref,
        ncorrectors=ncorrectors,
        inner_loops=inner_loops, outer_loops=outer_loops, progress=progress,
        transpose_stress=transpose_stress
        )

    return residuals
end

# An Euler Time term takes the current field as its old level, which each pass overwrites; CrankNicolson(0)
# is backward Euler with the level of the start of the step kept by the term
hold_old_levels(config) = @set config.schemes = map(config.schemes) do s
    s isa Schemes && s.time === Euler ? (@set s.time = CrankNicolson(0)) : s
end

# Setup for all compressible algorithms
function setup_unsteady_compressible_solvers(
    solver_variant, model, config;
    output=VTK(), pref=nothing, ncorrectors=0, inner_loops=2, outer_loops=1, progress=true,
    transpose_stress=true
    )

    (; solvers, schemes, runtime, hardware, boundaries, postprocess) = config

    @info "Extracting configuration and input fields..."

    (; U, p, Uf, pf) = model.momentum
    (; rho) = model.fluid
    mesh = model.domain

    @info "Pre-allocating fields..."

    ∇p = Grad{schemes.p.gradient}(p)
    mdotf = FaceScalarField(mesh)
    rhorDf = FaceScalarField(mesh)
    initialise!(rhorDf, 1.0)
    mueff = FaceScalarField(mesh)
    mueffgradUt = VectorField(mesh) # ∇·(μ_eff dev2((∇U)ᵀ)), stays zero if transpose_stress=false
    divHv = ScalarField(mesh)
    psi = ScalarField(mesh)


    gradU = Grad{schemes.U.gradient}(U) # also feeds the LinearUpwind face reconstruction

    @info "Defining models..."

    U_eqn = (
        Time{schemes.U.time}(rho, U)
        + Divergence{schemes.U.divergence}(mdotf, U, gradU.result)
        - Laplacian{schemes.U.laplacian}(mueff, U)
        ==
        - Source(∇p.result)
        + Source(mueffgradUt)
    ) → VectorEquation(U, boundaries.U)

    if typeof(model.fluid) <: WeaklyCompressible

        p_eqn = (
            Time{schemes.p.time}(psi, p)  # correction(fvm::ddt(p)) means d(p)/d(t) - d(pold)/d(t)
            - Laplacian{schemes.p.laplacian}(rhorDf, p)
            ==
            - Source(divHv)
        ) → ScalarEquation(p, boundaries.p)

    elseif typeof(model.fluid) <: Compressible

        pconv = FaceScalarField(mesh)

        p_eqn = (
            Time{schemes.p.time}(psi, p)
            - Laplacian{schemes.p.laplacian}(rhorDf, p)
            + Divergence{schemes.p.divergence}(pconv, p)
            ==
            -Source(divHv)
        ) → ScalarEquation(p, boundaries.p)
    end

    @info "Initialising preconditioners..."

    @reset U_eqn.preconditioner = set_preconditioner(solvers.U, U_eqn)
    @reset p_eqn.preconditioner = set_preconditioner(solvers.p, p_eqn)

    @info "Pre-allocating solvers..."

    @reset U_eqn.solver = _workspace(solvers.U, U_eqn, XDir())
    @reset p_eqn.solver = _workspace(solvers.p, p_eqn)

    @info "Initialising energy model..."
    energyModel = initialise(model.energy, model, mdotf, rho, p_eqn, config)

    @info "Initialising turbulence model..."
    turbulenceModel, config = initialise(model.turbulence, model, mdotf, p_eqn, config)

    residuals  = solver_variant(
        model, turbulenceModel, energyModel, ∇p, U_eqn, p_eqn, config; gradU=gradU,
        output=output,
        pref=pref,
        ncorrectors=ncorrectors,
        inner_loops=inner_loops, outer_loops=outer_loops, progress=progress,
        transpose_stress=transpose_stress)

    return residuals
end # end function

function CPISO(
    model, turbulenceModel, energyModel, ∇p, U_eqn, p_eqn, config;
    output=VTK(), pref=nothing, ncorrectors=0, inner_loops=2, outer_loops=1, progress=true,
    gradU=Grad{config.schemes.U.gradient}(model.momentum.U),
    transpose_stress=true)

    # Extract model variables and configuration
    (; U, p, Uf, pf) = model.momentum
    (; rho, rhof, nu, nuf) = model.fluid
    (; nut) = model.turbulence

    mesh = model.domain
    p_model = p_eqn.model
    (; solvers, schemes, runtime, hardware, boundaries, postprocess) = config
    (; iterations, write_interval) = runtime
    (; backend) = hardware

    postprocess = convert_time_to_iterations(postprocess,model,host_dt(runtime, _get_float(mesh)),iterations)
    mdotf = get_flux(U_eqn, 2)
    mueff = get_flux(U_eqn, 3)
    mueffgradUt = get_source(U_eqn, 2)
    rhorDf = get_flux(p_eqn, 2)
    divHv = get_source(p_eqn, 1)

    # Extract psi from the Time term in p_eqn (flux index 1)
    Psi = get_flux(p_eqn, 1)

    # Extract pconv for Compressible (flux index 3, after Time and Laplacian)
    pconv = nothing
    if typeof(model.fluid) <: Compressible
        pconv = get_flux(p_eqn, 3)
    end

    outputWriter = initialise_writer(output, model.domain)

    @info "Allocating working memory..."

    # Define aux fields
    gradUT = T(gradU)
    Uf = FaceVectorField(mesh)
    S = StrainRate(gradU, gradUT, U, Uf)

    n_cells = length(mesh.cells)
    pf = FaceScalarField(mesh)
    nueff = FaceScalarField(mesh)
    Hv = VectorField(mesh)
    rD = ScalarField(mesh)
    Psif = FaceScalarField(mesh)

    nonorthogonal_flux = ncorrectors > 0 ? FaceScalarField(mesh) : nothing

    # Pre-allocate auxiliary variables
    TF = _get_float(mesh)
    prev = KernelAbstractions.zeros(backend, TF, n_cells)
    p_boundary_reference = similar(prev)
    prevRhoK = KernelAbstractions.zeros(backend, TF, n_cells)

    # Pre-allocate vectors to hold residuals
    R_ux = ones(TF, iterations)
    R_uy = ones(TF, iterations)
    R_uz = ones(TF, iterations)
    R_p = ones(TF, iterations)


    # Initial calculations
    time = zero(TF) # assuming time=0
    interpolate!(Uf, U, config)
    correct_boundaries!(Uf, U, boundaries.U, time, config)
    flux!(mdotf, Uf, config)
    grad!(∇p, pf, p, boundaries.p, time, config)
    thermo_Psi!(model, Psi); thermo_Psi!(model, Psif, time, config);
    @. rho.values = Psi.values * p.values
    @. rhof.values = Psif.values * pf.values
    flux!(mdotf, Uf, rhof, config)
    continue_flux!(mdotf, model.momentum, mesh, nothing)

    limit_gradient!(schemes.p.limiter, ∇p, p, config)

    update_viscosity!(model.fluid, model.energy, config)
    transpose_stress && prime_face_nut!(model, boundaries, config)
    update_nueff!(nueff, nuf, model.turbulence, config)
    @. mueff.values = rhof.values*nueff.values
    mueffc = cell_mueff(rho, nu, model.turbulence) # cell μ_eff for the transpose stress
    grad!(gradU, Uf, U, boundaries.U, time, config) # for the stress term of the first time step
    limit_gradient!(schemes.U.limiter, gradU, U, config)

    xdir, ydir, zdir = XDir(), YDir(), ZDir()
    tflux = TimeFlux(U_eqn, mesh, boundaries.U; nonorthogonal=ncorrectors > 0)

    lagged = LaggedTerms(U_eqn, (mdotf, mueff, nueff, gradU.result,
        explicit_fields(turbulenceModel, model)...); levels=((p_eqn, p, Psi),),
        evaluate=() -> (eddy_viscosity!(turbulenceModel, model, S, time, config);
            update_effective_viscosity!(model, nueff, mueff, config)))

    dt_control = TimeStepControl((ConvectiveCo(),), model, config)

    @info "Starting CPISO loops..."

    bar = _progress_bar(iterations, progress)

    for iteration ∈ 1:iterations
        dt = time_step(dt_control)
        time += dt
        begin_time_flux!(tflux, mdotf, U, rho, nothing, dt; pressure=(p, ∇p))
        extrapolate_lagged!(lagged, time, dt, config) # explicit terms at the time level of the scheme

        # gradU and mueff of the start-of-step velocity (updated by turbulence! below)
        transpose_stress && transpose_stress!(
            mueffgradUt, mueff, gradU, boundaries.U, time, config; cell_mueff=mueffc)

        # Store previous values for next time step energy source terms
        @. model.energy.prevRhoK = rho.values*0.5*(U.x.values^2 + U.y.values^2 + U.z.values^2)
        @. model.energy.prevP = p.values

        rx = ry = rz = rp = zero(TF)
        for outer ∈ 1:outer_loops
        # Set up and solve momentum equations
        rx, ry, rz = solve_equation!(U_eqn, U, boundaries.U, solvers.U, xdir, ydir, zdir, config;
            rho_prev=rho, time=time)

        # Energy after correctors so dp/dt = (p_corrected - prevP)/dt ≠ 0
        energy!(energyModel, model, mdotf, ∇p, gradU, mueff, time, dt, config)
        thermo_Psi!(model, Psi); thermo_Psi!(model, Psif, time, config);

        # Pressure correction setup (outside corrector loop)
        inverse_diagonal!(rD, U_eqn, config)
        interpolate!(rhorDf, rD, config)
        correct_interpolation_periodic(rhorDf, rD, boundaries.U, config)
        @. rhorDf.values *= rhof.values

        remove_pressure_source!(U_eqn, ∇p, config)

        for i ∈ 1:inner_loops
            H!(Hv, U, U_eqn, config)

            # Interpolate faces
            interpolate!(Uf, Hv, config) # Careful: reusing Uf for interpolation
            correct_boundaries!(Uf, Hv, boundaries.U, time, config)

            if typeof(model.fluid) <: Compressible

                flux!(pconv, Uf, config)
                time_flux!(tflux, pconv, rD, boundaries.U, time, config; rhof=rhof)
                @. pconv.values *= Psif.values
                flux!(mdotf, Uf, config)
                time_flux!(tflux, mdotf, rD, boundaries.U, time, config; rhof=rhof)
                @. mdotf.values *= rhof.values
                interpolate!(pf, p, config)
                correct_boundaries!(pf, p, boundaries.p, time, config)
                @. mdotf.values -= mdotf.values*Psif.values*pf.values/rhof.values
                div!(divHv, mdotf, config)

            elseif typeof(model.fluid) <: WeaklyCompressible

                flux!(mdotf, Uf, config)
                time_flux!(tflux, mdotf, rD, boundaries.U, time, config; rhof=rhof)
                @. mdotf.values *= rhof.values
                div!(divHv, mdotf, config)
            end

            # Pressure calculations
            @. prev = p.values
            @. p_boundary_reference = p.values
            if ncorrectors == 0
                rp = solve_equation!(p_eqn, p, boundaries.p, solvers.p, config; ref=nothing, time=time)
            end

            # Non-orthogonal correction: every pressure solve carries the explicit
            # non-orthogonal source (see CSIMPLE)
            for j ∈ 1:nonorthogonal_solves(ncorrectors)
                grad!(∇p, pf, p, boundaries.p, time, config)
                limit_gradient!(schemes.p.limiter, ∇p, p, config)
                @. p_boundary_reference = p.values
                discretise!(p_eqn, p, config; time)
                apply_boundary_conditions!(p_eqn, boundaries.p, nothing, time, config)
                setReference!(p_eqn, pref, 1, config)
                nonorthogonal_face_correction(
                    p_eqn, ∇p, rhorDf, config; correction=nonorthogonal_flux)
                update_preconditioner!(p_eqn.preconditioner, p.mesh, config)
                rp = solve_system!(p_eqn, solvers.p, p, nothing, config)
            end

            if !isnothing(solvers.p.limit)
                pmin = solvers.p.limit[1]; pmax = solvers.p.limit[2]
                clamp!(p.values, pmin, pmax)
            end

            # All pressure-dependent fluxes use the unrelaxed pressure solution.
            grad!(∇p, pf, p, boundaries.p, time, config)
            limit_gradient!(schemes.p.limiter, ∇p, p, config)

            if typeof(model.fluid) <: Compressible
                add_pressure_convection_flux!(mdotf, pconv, p, pf, schemes.p.divergence(), config)
            end
            correct_mass_flux!(
                mdotf, p_eqn, config;
                previous=p_boundary_reference, time=time,
                nonorthogonal=nonorthogonal_flux)

            pressure_relaxation = i == inner_loops ? one(solvers.p.relax) : solvers.p.relax
            explicit_relaxation!(p, prev, pressure_relaxation, config)
            grad!(∇p, pf, p, boundaries.p, time, config)
            limit_gradient!(schemes.p.limiter, ∇p, p, config)

            # TO-DO: this needs to be exposed to users eventually
            @. rho.values = max.(Psi.values * p.values, 0.001)
            @. rhof.values = max.(Psif.values * pf.values, 0.001)

            # Velocity and boundaries correction
            correct_velocity!(U, Hv, ∇p, rD, config)

        end # corrector loop end
        end # outer loop end

        # Turbulence outside corrector loop
        turbulence!(turbulenceModel, model, S, prev, time, config)
        update_effective_viscosity!(model, nueff, mueff, config)

        
        update_time_step!(dt_control, model, config, iteration + 1) # dt of the next iteration
        courant, = courant_numbers(dt_control)

        R_ux[iteration] = rx
        R_uy[iteration] = ry
        R_uz[iteration] = rz
        R_p[iteration] = rp

    isnothing(bar) || ProgressMeter.next!(
        bar, showvalues = [
            (:time, time),
            (:Courant, courant),
            (:Ux, R_ux[iteration]),
            (:Uy, R_uy[iteration]),
            (:Uz, R_uz[iteration]),
            (:p, R_p[iteration]),
            turbulenceModel.state.residuals...,
            energyModel.state.residuals
            ]
        )
    runtime_postprocessing!(postprocess,iteration,iterations,S,time,config)

        if iteration%write_interval + signbit(write_interval) == 0
            save_output(model, outputWriter, iteration, time, config)
            save_postprocessing(postprocess,iteration,time,mesh,outputWriter,config.boundaries)
        end

    end # end for loop

    store_flux!(model.momentum, mdotf)
    return (Ux=R_ux, Uy=R_uy, Uz=R_uz, p=R_p)
end

# molecular, effective and dynamic viscosities from the current fields
function update_effective_viscosity!(model, nueff, mueff, config)
    (; rho, rhof, nu, nuf) = model.fluid
    update_viscosity!(model.fluid, model.energy, config)
    update_nueff!(nueff, nuf, model.turbulence, config)
    @. mueff.values = rhof.values*nueff.values
    if model.turbulence isa Laminar
        @. model.energy.mueff_cell.values = rho.values*nu.values
    else
        @. model.energy.mueff_cell.values = rho.values*(nu.values + model.turbulence.nut.values)
    end
end

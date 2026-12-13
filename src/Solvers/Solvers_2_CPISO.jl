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

    residuals = with_clock(_get_float(model.domain)) do
        setup_unsteady_compressible_solvers(
            CPISO, model, config;
            output=output,
            pref=pref,
            ncorrectors=ncorrectors,
            inner_loops=inner_loops, outer_loops=outer_loops, progress=progress,
            transpose_stress=transpose_stress
            )
    end

    return residuals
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

    bindings = Bindings(; mesh, schemes, boundaries, fields=(; U, p))
    ∇p = bind!(bindings, grad(p; buffer=pf))
    mdotf = FaceScalarField(mesh)
    rhorDf = FaceScalarField(mesh)
    initialise!(rhorDf, 1.0)
    mueff = FaceScalarField(mesh)
    divHv = ScalarField(mesh)
    psi = ScalarField(mesh)


    gradU = bind!(bindings, grad(U; buffer=Uf)) # also feeds the LinearUpwind face reconstruction

    @info "Defining models..."

    U_eqn = Equation(
        Time(rho, U) + Divergence(mdotf, U) - _viscous_stress(mueff, U, cell_mueff(rho, model.fluid.nu, model.turbulence), transpose_stress) == 0;
        name=:U, mesh, bcs=boundaries.U, schemes=schemes.U, solver=solvers.U, runtime,
        bindings)

    pconv = model.fluid isa Compressible ? FaceScalarField(mesh) : nothing
    # correction(fvm::ddt(p)) means d(p)/d(t) - d(pold)/d(t)
    p_eqn = Equation(
        Time(psi, p) + _compressible_pressure_terms(model.fluid, rhorDf, pconv, p)
        == -Source(divHv);
        name=:p, mesh, bcs=boundaries.p, schemes=schemes.p, solver=solvers.p, runtime,
        relaxation=Explicit(), correctors=ncorrectors, grad=∇p, bindings,
        limit=solvers.p.limit)

    @info "Initialising energy model..."
    energyModel = initialise(model.energy, model, mdotf, rho, p_eqn.eqn, config)

    @info "Initialising turbulence model..."
    turbulenceModel, config = initialise(model.turbulence, model, mdotf, p_eqn.eqn, config)

    residuals  = solver_variant(
        model, turbulenceModel, energyModel, ∇p, U_eqn, p_eqn, config; gradU,
        fields=(; mdotf, mueff, rhorDf, divHv, Psi=psi, pconv),
        output, pref, ncorrectors, inner_loops, outer_loops, progress, transpose_stress)

    return residuals
end # end function

function CPISO(
    model, turbulenceModel, energyModel, ∇p, U_eqn, p_eqn, config; gradU, fields,
    output=VTK(), pref=nothing, ncorrectors=0, inner_loops=2, outer_loops=1, progress=true,
    transpose_stress=true)

    # Extract model variables and configuration
    (; U, p, Uf, pf) = model.momentum
    (; rho, rhof, nu, nuf) = model.fluid
    (; nut) = model.turbulence

    mesh = model.domain
    (; solvers, schemes, runtime, hardware, boundaries, postprocess) = config
    (; iterations, write_interval) = runtime
    (; backend) = hardware

    postprocess = convert_time_to_iterations(postprocess,model,host_dt(runtime, _get_float(mesh)),iterations)
    (; mdotf, mueff, rhorDf, divHv, Psi, pconv) = fields

    outputWriter = initialise_writer(output, model.domain)

    @info "Allocating working memory..."

    # Define aux fields
    gradUT = T(gradU)
    Uf = FaceVectorField(mesh)
    S = StrainRate(gradU, gradUT, U, Uf)

    nueff = FaceScalarField(mesh)
    Hv = VectorField(mesh)
    rD = ScalarField(mesh)
    Psif = FaceScalarField(mesh)

    Uface = FaceView(U; mesh, bcs=boundaries.U, buffer=Uf)
    Hvface = FaceView(Hv; mesh, bcs=boundaries.U, buffer=Uf) # reuses Uf
    div_Hv = Div(mdotf; mesh, result=divHv)
    pface = FaceView(p; mesh, bcs=boundaries.p, buffer=pf)

    # Pre-allocate auxiliary variables
    TF = _get_float(mesh)

    # Pre-allocate vectors to hold residuals
    R_ux = ones(TF, iterations)
    R_uy = ones(TF, iterations)
    R_uz = ones(TF, iterations)
    R_p = ones(TF, iterations)


    # Initial calculations
    time = zero(TF) # assuming time=0
    clock = ∇p.clock
    clock.time = time
    flux!(mdotf, Uface)
    grad!(∇p)
    thermo_Psi!(model, Psi); thermo_Psi!(model, Psif, time, config);
    @. rho.values = Psi.values * p.values
    @. rhof.values = Psif.values * pf.values
    flux!(mdotf, Uf, rhof)
    continue_flux!(mdotf, model.momentum, mesh, nothing)

    update_viscosity!(model.fluid, model.energy, config)
    transpose_stress && prime_face_nut!(model, boundaries, config)
    update_nueff!(nueff, nuf, model.turbulence)
    @. mueff.values = rhof.values*nueff.values
    grad!(gradU) # for the stress term of the first time step

    tflux = TimeFlux(U_eqn.eqn, mesh, boundaries.U)

    lagged = LaggedTerms(U_eqn.eqn, (mdotf, mueff, nueff, gradU.result,
        explicit_fields(turbulenceModel, model)...); levels=((p_eqn.eqn, p, Psi),),
        evaluate=() -> (eddy_viscosity!(turbulenceModel, model, S, time, config);
            update_effective_viscosity!(model, nueff, mueff, config)))

    dt_control = TimeStepControl((ConvectiveCo(),), model, config)

    @info "Starting CPISO loops..."

    bar = _progress_bar(iterations, progress)

    for iteration ∈ 1:iterations
        dt = time_step(dt_control)
        time += dt
        clock.time = time
        begin_time_flux!(tflux, mdotf, U, rho, nothing, dt; pressure=(p, ∇p))
        extrapolate_lagged!(lagged, time, dt, config) # explicit terms at the time level of the scheme


        # Store previous values for next time step energy source terms
        @. model.energy.prevRhoK = rho.values*0.5*(U.x.values^2 + U.y.values^2 + U.z.values^2)
        @. model.energy.prevP = p.values

        rx = ry = rz = rp = zero(TF)
        for outer ∈ 1:outer_loops
        clock.pass = outer # the explicit viscous stress is computed on the first pass only
        # Set up and solve momentum equations
        rx, ry, rz = map(s -> s.initial_residual, solve!(U_eqn, -∇p))

        # Energy after correctors so dp/dt = (p_corrected - prevP)/dt ≠ 0
        energy!(energyModel, model, mdotf, ∇p, gradU, mueff, time, dt, config)
        thermo_Psi!(model, Psi); thermo_Psi!(model, Psif, time, config);

        # Pressure correction setup (outside corrector loop)
        inverse_diagonal!(rD, U_eqn.eqn)
        interpolate!(rhorDf, rD)
        correct_interpolation_periodic(rhorDf, rD, boundaries.U, config)
        @. rhorDf.values *= rhof.values

        for i ∈ 1:inner_loops
            H!(Hv, U_eqn.eqn)

            interpolate!(Hvface)

            if typeof(model.fluid) <: Compressible

                flux!(pconv, Uf)
                time_flux!(tflux, pconv, rD, boundaries.U, time, config; rhof=rhof)
                @. pconv.values *= Psif.values
                flux!(mdotf, Uf)
                time_flux!(tflux, mdotf, rD, boundaries.U, time, config; rhof=rhof)
                @. mdotf.values *= rhof.values
                interpolate!(pface)
                @. mdotf.values -= mdotf.values*Psif.values*pf.values/rhof.values
                div!(div_Hv)

            elseif typeof(model.fluid) <: WeaklyCompressible

                flux!(mdotf, Uf)
                time_flux!(tflux, mdotf, rD, boundaries.U, time, config; rhof=rhof)
                @. mdotf.values *= rhof.values
                div!(div_Hv)
            end

            # the uncorrected solve takes no reference, as before
            rp = solve!(p_eqn; reference=ncorrectors > 0 ? pref : nothing).initial_residual

            # All pressure-dependent fluxes use the unrelaxed pressure solution.
            grad!(∇p)

            if typeof(model.fluid) <: Compressible
                add_pressure_convection_flux!(mdotf, pconv, p, pf, schemes.p.divergence, config)
            end
            correct_mass_flux!(
                mdotf, p_eqn.eqn, config;
                previous=boundary_reference(p_eqn), time=time,
                nonorthogonal=p_eqn.correction)

            relax!(p_eqn; factor=i == inner_loops ? one(solvers.p.relax) : solvers.p.relax)
            grad!(∇p)

            # TO-DO: this needs to be exposed to users eventually
            @. rho.values = max.(Psi.values * p.values, 0.001)
            @. rhof.values = max.(Psif.values * pf.values, 0.001)

            # Velocity and boundaries correction
            correct_velocity!(U, Hv, ∇p, rD)

        end # corrector loop end
        end # outer loop end
        clock.pass = 1

        # Turbulence outside corrector loop
        turbulence!(turbulenceModel, model, S, p_eqn.presolve, time, config)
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
    update_nueff!(nueff, nuf, model.turbulence)
    @. mueff.values = rhof.values*nueff.values
    if model.turbulence isa Laminar
        @. model.energy.mueff_cell.values = rho.values*nu.values
    else
        @. model.energy.mueff_cell.values = rho.values*(nu.values + model.turbulence.nut.values)
    end
end

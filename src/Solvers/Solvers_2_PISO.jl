export piso!

"""
    cpiso!(model, config; 
        output=VTK(), pref=nothing, ncorrectors=0, inner_loops=0, progress=true)

Incompressible and transient variant of the SIMPLE algorithm to solving coupled momentum and mass conservation equations. 

# Input arguments

- `model` reference to a `Physics` model defined by the user.
- `config` Configuration structure defined by the user with solvers, schemes, runtime and hardware structures configuration details.
- `output` select the format used for simulation results from `VTK()` or `OpenFOAM` (default = `VTK()`)
- `pref` Reference pressure value for cases that do not have a pressure defining BC. Incompressible solvers only (default = `nothing`)
- `ncorrectors` number of non-orthogonality correction loops (default = `0`)
- `inner_loops` number to inner loops used in transient solver based on PISO algorithm (default = `0`)
- `transpose_stress` include the explicit viscous stress ∇·(ν_eff dev2((∇U)ᵀ)) in the momentum equation (default = `true`)

# Output

- `Ux` Vector of x-velocity residuals for each iteration.
- `Uy` Vector of y-velocity residuals for each iteration.
- `Uz` Vector of y-velocity residuals for each iteration.
- `p` Vector of pressure residuals for each iteration.
"""
function piso!(
    model, config;
    output=VTK(), pref=nothing, ncorrectors=0, inner_loops=2, progress=true,
    petsc_options="", restart=nothing, transpose_stress=true)
    check_distributed_support(:PISO, model)
    check_time_schemes(config.schemes)

    residuals = with_clock(_get_float(model.domain)) do
        setup_incompressible_solvers(
            PISO, model, config;
            output=output,
            pref=pref,
            ncorrectors=ncorrectors,
            inner_loops=inner_loops, progress=progress,
            petsc_options=petsc_options,
            restart=restart,
            transpose_stress=transpose_stress
            )
    end

    return residuals
end

function PISO(
    model, turbulenceModel, ∇p, U_eqn, p_eqn, config; gradU, fields,
    output=VTK(), pref=nothing, inner_loops=2, progress=true, restart=nothing, transpose_stress=true
    )
    
    # Extract model variables and configuration
    (; U, p, Uf, pf) = model.momentum
    (; nu) = model.fluid
    mesh = model.domain
    (; solvers, schemes, runtime, hardware, boundaries, postprocess) = config
    (; iterations, write_interval) = runtime
    (; backend) = hardware

    distributed = is_distributed_mesh(mesh)

    postprocess = convert_time_to_iterations(postprocess,model,host_dt(runtime, _get_float(mesh)),iterations)
    (; mdotf, nueff, rDf, divHv) = fields

    # a negative write_interval writes nothing, so the writer (host mesh copy, VTK strings) is never built
    outputWriter = signbit(write_interval) ? nothing : initialise_writer(output, model.domain)
    attach_state!(outputWriter, mdotf, config.runtime.dt)

    @info "Allocating working memory..."

    # Define aux fields
    gradUT = T(gradU)
    Uf = FaceVectorField(mesh)
    S = StrainRate(gradU, gradUT, U, Uf)

    Hv = VectorField(mesh)
    rD = ScalarField(mesh)
    Uface = FaceView(U; mesh, bcs=boundaries.U, buffer=Uf)
    Hvface = FaceView(Hv; mesh, bcs=boundaries.U, buffer=Uf) # reuses Uf
    div_Hv = Div(mdotf; mesh, result=divHv)

    # Pre-allocate auxiliary variables
    TF = _get_float(mesh)

    # Pre-allocate vectors to hold residuals
    R_ux = ones(TF, iterations)
    R_uy = ones(TF, iterations)
    R_uz = ones(TF, iterations)
    R_p = ones(TF, iterations)

    # Initial calculations
    time = zero(TF) # assuming time=0
    start, restart_time = restart_fields!(mesh, model, restart, config)
    restart_time === nothing || (time = TF(restart_time))
    clock = ∇p.clock
    clock.time = time
    sync!(U, mesh, config); sync!(p, mesh, config) # prime ghosts (no-op serial)
    flux!(mdotf, Uface)
    continue_flux!(mdotf, model.momentum, mesh, restart)
    restart_flux!(mesh, mdotf, restart, config)
    grad!(∇p)
    grad!(gradU) # for the stress term of the first time step

    transpose_stress && prime_face_nut!(model, boundaries, config)
    update_nueff!(nueff, nu, model.turbulence)

    tflux = TimeFlux(U_eqn.eqn, mesh, boundaries.U)
    lagged = LaggedTerms(U_eqn.eqn, (mdotf, nueff, gradU.result, explicit_fields(turbulenceModel, model)...);
        evaluate=explicit_terms(turbulenceModel, model, S, nueff, nu, time, config))

    dt_control = TimeStepControl((ConvectiveCo(),), model, config) # after restart, which may set dt

    @info "Starting PISO loops..."

    bar = _progress_bar(iterations, progress && !distributed)


    for iteration ∈ start+1:iterations
        dt = time_step(dt_control)
        time += dt
        clock.time = time
        begin_time_flux!(tflux, mdotf, U, nothing, nothing, dt; pressure=(p, ∇p))
        extrapolate_lagged!(lagged, time, dt, config) # explicit terms at the time level of the scheme

        rx, ry, rz = map(s -> s.initial_residual, solve!(U_eqn, -∇p))

        # Pressure correction
        inverse_diagonal!(rD, U_eqn.eqn)
        interpolate!(rDf, rD)
        correct_interpolation_periodic(rDf, rD, boundaries.U, config)

        rp = 0.0
        for i ∈ 1:inner_loops
            H!(Hv, U_eqn.eqn)

            flux!(mdotf, Hvface)
            time_flux!(tflux, mdotf, rD, boundaries.U, time, config)
            div!(div_Hv)

            rp = solve!(p_eqn; reference=pref).initial_residual

            # Close continuity before relaxing pressure for the velocity correction.
            correct_mass_flux!(
                mdotf, p_eqn.eqn, config;
                previous=boundary_reference(p_eqn), time=time,
                nonorthogonal=p_eqn.correction)

            relax!(p_eqn; factor=i == inner_loops ? one(solvers.p.relax) : solvers.p.relax)
            grad!(∇p)
            correct_velocity!(U, Hv, ∇p, rD)

        end # corrector loop end

        # correct_mass_flux!(mdotf, p, rDf, config) # new approach

    turbulence!(turbulenceModel, model, S, p_eqn.presolve, time, config)
    update_nueff!(nueff, nu, model.turbulence)


    update_time_step!(dt_control, model, config, iteration + 1) # dt of the next iteration
    courant, = courant_numbers(dt_control)


    R_ux[iteration] = rx
    R_uy[iteration] = ry
    R_uz[iteration] = rz
    R_p[iteration] = rp

    isnothing(bar) || ProgressMeter.next!(
        bar, showvalues = [
            (:dt, dt),
            (:time, time),
            (:Courant, courant),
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
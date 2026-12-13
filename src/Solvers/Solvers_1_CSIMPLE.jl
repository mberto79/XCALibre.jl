export csimple!

"""
    csimple!(
        model_in, config; 
        output=VTK(), pref=nothing, ncorrectors=0, inner_loops=0, progress=true,
        transpose_stress=true, consistent=false
    )

Compressible variant of the SIMPLE algorithm with a sensible enthalpy transport equation for the energy. 

# Input arguments

- `model` reference to a `Physics` model defined by the user.
- `config` Configuration structure defined by the user with solvers, schemes, runtime and hardware structures configuration details.
- `output` select the format used for simulation results from `VTK()` or `OpenFOAM` (default = `VTK()`)
- `pref` Reference pressure value for cases that do not have a pressure defining BC. Incompressible solvers only (default = `nothing`)
- `ncorrectors` number of non-orthogonality correction loops (default = `0`)
- `inner_loops` number to inner loops used in transient solver based on PISO algorithm (default = `0`)
- `transpose_stress` include the explicit viscous stress ∇·(μ_eff dev2((∇U)ᵀ)) in the momentum equation (default = `true`)
- `consistent` use the consistent (SIMPLEC) pressure–velocity coupling (default = `false`). The pressure equation and the velocity and face-flux corrections then use rDt = V/(a_P + Σ a_N), the inverse row sum of the under-relaxed momentum matrix (a_N ≤ 0 are its off-diagonal coefficients), instead of rD = V/a_P. Unlike rD, rDt does not shrink with the velocity relaxation factor, so the pressure Laplacian keeps its weight against the compressibility term ∇·(ψ_f ((H/a_P)·S) p) of `Compressible` fluids, which can keep steady transonic runs stable where the default coupling amplifies round-off until the run diverges. The converged solution is unchanged; only the path to it differs. Rows with Σ_N a_N + a_P ≤ 10⁻³ a_P keep rD

# Output

- `Ux` Vector of x-velocity residuals for each iteration.
- `Uy` Vector of y-velocity residuals for each iteration.
- `Uz` Vector of y-velocity residuals for each iteration.
- `p` Vector of pressure residuals for each iteration.
- `e` Vector of energy residuals for each iteration.

"""
function csimple!(
    model, config;
    output=VTK(), pref=nothing, ncorrectors=0, inner_loops=0, progress=true, transpose_stress=true,
    consistent=false
    )
    check_distributed_support(:CSIMPLE, model)
    reject_crank_nicolson(config.schemes, "csimple!",
        "a steady solver has no time levels; use SteadyState")

    residuals = with_clock(_get_float(model.domain)) do
        setup_compressible_solvers(
            CSIMPLE, model, config; 
            output=output,
            pref=pref, 
            ncorrectors=ncorrectors, 
            inner_loops=inner_loops, progress=progress,
            transpose_stress=transpose_stress,
            consistent=consistent
            )
    end
    return residuals
end

# Setup for all compressible algorithms
function setup_compressible_solvers(
    solver_variant, model, config; 
    output=VTK(), pref=nothing, ncorrectors=0, inner_loops=0, progress=true,
    transpose_stress=true, consistent=false
    ) 

    (; solvers, schemes, runtime, hardware, boundaries) = config

    @info "Extracting configuration and input fields..."

    # model = adapt(hardware.backend, model_in)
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

    gradU = bind!(bindings, grad(U; buffer=Uf)) # also feeds the LinearUpwind face reconstruction

    @info "Defining models..."

    U_eqn = Equation(
        Time(rho, U) + Divergence(mdotf, U) - _viscous_stress(mueff, U, cell_mueff(rho, model.fluid.nu, model.turbulence), transpose_stress) == 0;
        name=:U, mesh, bcs=boundaries.U, schemes=schemes.U, solver=solvers.U, runtime,
        bindings)

    pconv = model.fluid isa Compressible ? FaceScalarField(mesh) : nothing
    p_eqn = Equation(
        _compressible_pressure_terms(model.fluid, rhorDf, pconv, p) == -Source(divHv);
        name=:p, mesh, bcs=boundaries.p, schemes=schemes.p, solver=solvers.p, runtime,
        relaxation=Explicit(), correctors=ncorrectors, grad=∇p, bindings,
        limit=solvers.p.limit)

    @info "Initialising energy model..."
    energyModel = initialise(model.energy, model, mdotf, rho, p_eqn.eqn, config)

    @info "Initialising turbulence model..."
    turbulenceModel, config = initialise(model.turbulence, model, mdotf, p_eqn.eqn, config)

    residuals  = solver_variant(
        model, turbulenceModel, energyModel, ∇p, U_eqn, p_eqn, config; gradU,
        fields=(; mdotf, mueff, rhorDf, divHv, pconv),
        output, pref, ncorrectors, progress, transpose_stress, consistent)

    return residuals    
end # end function

_compressible_pressure_terms(::WeaklyCompressible, rhorDf, pconv, p) = -Laplacian(rhorDf, p)
_compressible_pressure_terms(::Compressible, rhorDf, pconv, p) = -Laplacian(rhorDf, p) + Divergence(pconv, p)

function CSIMPLE(
    model, turbulenceModel, energyModel, ∇p, U_eqn, p_eqn, config; gradU, fields,
    output=VTK(), pref=nothing, ncorrectors=0, progress=true, transpose_stress=true, consistent=false
    )
    
    # Extract model variables and configuration
    (; U, p, Uf, pf) = model.momentum
    (; nu, nuf, rho, rhof) = model.fluid
    (; nut) = model.turbulence

    mesh = model.domain
    (; solvers, schemes, runtime, hardware, boundaries, postprocess) = config
    check_steady_runtime(model, runtime)
    (; iterations, write_interval) = runtime
    (; backend) = hardware
    
    dt_host = host_dt(runtime, _get_float(mesh))
    
    postprocess = convert_time_to_iterations(postprocess,model,dt_host,iterations)
    (; mdotf, mueff, rhorDf, divHv, pconv) = fields

    outputWriter = initialise_writer(output, model.domain)
    
    @info "Allocating working memory..."

    # Define aux fields 
    gradUT = T(gradU)
    S = StrainRate(gradU, gradUT, U, Uf)

    nueff = FaceScalarField(mesh)
    Hv = VectorField(mesh)
    rD = ScalarField(mesh)
    rDt = consistent ? ScalarField(mesh) : rD # consistent coupling coefficient (aliases rD if off)
    Psi = ScalarField(mesh)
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
    R_e = ones(TF, iterations)
    
    # Initial calculations
    time = zero(TF) # assuming time=0
    clock = ∇p.clock
    clock.time = time
    interpolate!(Uface)
    grad!(∇p)
    thermo_Psi!(model, Psi); thermo_Psi!(model, Psif, time, config);
    @. rho.values = Psi.values * p.values
    @. rhof.values = Psif.values * pf.values
    flux!(mdotf, Uf, rhof)
    continue_flux!(mdotf, model.momentum, mesh, nothing)
    update_viscosity!(model.fluid, model.energy, config)
    transpose_stress && prime_face_nut!(model, boundaries, config)
    update_nueff!(nueff, nuf, model.turbulence)
    @. mueff.values = nueff.values * rhof.values
    grad!(gradU) # for the stress term of the first iteration


    @info "Starting CSIMPLE loops..."

    bar = _progress_bar(iterations, progress)

    for iteration ∈ 1:iterations
        time = iteration
        clock.time = time


        # Store previous values for next time step energy source terms
        @. model.energy.prevRhoK = rho.values*0.5*(U.x.values^2 + U.y.values^2 + U.z.values^2)
        @. model.energy.prevP = p.values

        # Set up and solve momentum equations
        rx, ry, rz = map(s -> s.initial_residual, solve!(U_eqn, -∇p))

        # Solve energy equation and update thermo properties
        energy!(energyModel, model, mdotf, ∇p, gradU, mueff, time, dt_host, config)
        thermo_Psi!(model, Psi)
        thermo_Psi!(model, Psif, time, config)

        # Pressure correction
        inverse_diagonal!(rD, U_eqn.eqn)
        consistent && consistent_inverse_diagonal!(rDt, rD, U_eqn.eqn, config)
        interpolate!(rhorDf, rDt)
        correct_interpolation_periodic(rhorDf, rDt, boundaries.U, config)
        @. rhorDf.values *= rhof.values

        H!(Hv, U_eqn.eqn)
        
        interpolate!(Hvface)

        if typeof(model.fluid) <: Compressible
            flux!(pconv, Uf)
            @. pconv.values *= Psif.values

            flux!(mdotf, Uf)
            @. mdotf.values *= rhof.values
            interpolate!(pface)
            @. mdotf.values -= mdotf.values*Psif.values*pf.values/rhof.values
            consistent && consistent_flux!(mdotf, rhof, rDt, rD, p, pf, config)
            div!(div_Hv)

        elseif typeof(model.fluid) <: WeaklyCompressible
            flux!(mdotf, Uf)
            @. mdotf.values *= rhof.values
            if consistent
                interpolate!(pface)
                consistent_flux!(mdotf, rhof, rDt, rD, p, pf, config)
            end
            div!(div_Hv)
        end
        # cell part of the consistent correction, after the face fluxes were built from H/a_P
        consistent && consistent_H!(Hv, rDt, rD, ∇p, config)
        
        # the uncorrected solve takes no reference, as before
        rp = solve!(p_eqn; reference=ncorrectors > 0 ? pref : nothing).initial_residual

        # Correct pressure-dependent fluxes before under-relaxing cell pressure.
        grad!(∇p)
        if typeof(model.fluid) <: Compressible
            add_pressure_convection_flux!(mdotf, pconv, p, pf, schemes.p.divergence, config)
        end
        correct_mass_flux!(
            mdotf, p_eqn.eqn, config;
            previous=boundary_reference(p_eqn), time=time,
            nonorthogonal=p_eqn.correction)

        relax!(p_eqn)
        grad!(∇p)
        correct_velocity!(U, Hv, ∇p, rDt)
        
        # Perform turbulence calculations and update eddy viscosity
        turbulence!(turbulenceModel, model, S, p_eqn.presolve, time, config)
        update_viscosity!(model.fluid, model.energy, config)
        update_nueff!(nueff, nuf, model.turbulence)

        if typeof(model.fluid) <: WeaklyCompressible
            rhorelax = solvers.p.relax
            @. rho.values = rho.values * (1-rhorelax) + Psi.values * p.values * rhorelax
            @. rhof.values = rhof.values * (1-rhorelax) + Psif.values * pf.values * rhorelax
        else
            @. rho.values = Psi.values * p.values
            @. rhof.values = Psif.values * pf.values
        end

        # update turbulent dynamic viscosity
        @. mueff.values = rhof.values*nueff.values
        if model.turbulence isa Laminar 
            @. model.energy.mueff_cell.values = rho.values*nu.values 
        else
            @. model.energy.mueff_cell.values = rho.values*(nu.values + nut.values)
        end



        # stor residuals and check for convergence
        R_ux[iteration] = rx
        R_uy[iteration] = ry
        R_uz[iteration] = rz
        R_p[iteration] = rp

        Uz_convergence = true
        if _base_mesh(mesh) isa Mesh3
            Uz_convergence = rz <= solvers.U.convergence
        end

        if (R_ux[iteration] <= solvers.U.convergence && 
            R_uy[iteration] <= solvers.U.convergence && 
            Uz_convergence &&
            R_p[iteration] <= solvers.p.convergence &&
            turbulenceModel.state.converged)

            isnothing(bar) || (bar.n = iteration; finish!(bar))
            @info "Simulation converged in $iteration iterations!"
            if !signbit(write_interval)
                save_output(model, outputWriter, iteration, time, config)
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
                turbulenceModel.state.residuals...,
                energyModel.state.residuals
                ]
            )
        runtime_postprocessing!(postprocess,iteration,iterations,S,time,config)
        if iteration%write_interval + signbit(write_interval) == 0      
            save_output(model, outputWriter, iteration, time, config)
            save_postprocessing(
                postprocess,iteration,time,mesh,outputWriter,config.boundaries)
        end

    end # end for loop

    store_flux!(model.momentum, mdotf)
    return (Ux=R_ux, Uy=R_uy, Uz=R_uz, p=R_p, e=R_e)
end

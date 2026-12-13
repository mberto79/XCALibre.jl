export simple_MRF!

"""
    simple!(model_in, config; 
        output=VTK(), pref=nothing, ncorrectors=0, inner_loops=0, progress=true)

Incompressible variant of the SIMPLE algorithm to solving coupled momentum and mass conservation equations.

# Input arguments

- `model` reference to a `Physics` model defined by the user.
- `config` Configuration structure defined by the user with solvers, schemes, runtime and hardware structures configuration details.
- `output` select the format used for simulation results from `VTK()` or `OpenFOAM` (default = `VTK()`)
- `pref` Reference pressure value for cases that do not have a pressure defining BC. Incompressible solvers only (default = `nothing`)
- `ncorrectors` number of non-orthogonality correction loops (default = `0`)
- `inner_loops` number to inner loops used in transient solver based on PISO algorithm (default = `0`)
- `transpose_stress` include the explicit viscous stress ∇·(ν_eff dev2((∇U)ᵀ)) in the momentum equation (default = `true`)

# Output

This function returns a `NamedTuple` for accessing the residuals (e.g. `residuals.Ux`) with the following entries:

- `Ux` Vector of x-velocity residuals for each iteration.
- `Uy` Vector of y-velocity residuals for each iteration.
- `Uz` Vector of y-velocity residuals for each iteration.
- `p` Vector of pressure residuals for each iteration.

"""
function simple_MRF!(
    model, config; 
    output=VTK(), pref=nothing, ncorrectors=0, inner_loops=0, progress=true,
    transpose_stress=true
    )
    check_distributed_support(:SIMPLE_MRF, model)
    reject_crank_nicolson(config.schemes, "simple_MRF!",
        "a steady solver has no time levels; use SteadyState")

    residuals = with_clock(_get_float(model.domain)) do
        setup_incompressible_solvers_MRF(
            SIMPLE_MRF, model, config; 
            output=output,
            pref=pref, 
            ncorrectors=ncorrectors, 
            inner_loops=inner_loops, progress=progress,
            transpose_stress=transpose_stress
            )
    end

    return residuals
end

function setup_incompressible_solvers_MRF(
    solver_variant, model, config; 
    output=VTK(), pref=nothing, ncorrectors=0, inner_loops=0, progress=true,
    transpose_stress=true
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
    omegaU = VectorField(mesh)

    gradU = bind!(bindings, grad(U; buffer=Uf)) # also feeds the LinearUpwind face reconstruction

    @info "Defining models..."

    U_eqn = Equation(
        Time(U) + Divergence(mdotf, U) - _viscous_stress(nueff, U, cell_nueff(model.fluid.nu, model.turbulence), transpose_stress)
        == -Source(omegaU);
        name=:U, mesh, bcs=boundaries.U, schemes=schemes.U, solver=solvers.U, runtime,
        bindings)
    p_eqn = Equation(
        -Laplacian(rDf, p) == -Source(divHv);
        name=:p, mesh, bcs=boundaries.p, schemes=schemes.p, solver=solvers.p, runtime,
        relaxation=Explicit(), correctors=ncorrectors, grad=∇p)

    @info "Initialising turbulence model..."
    turbulenceModel, config = initialise(model.turbulence, model, mdotf, p_eqn.eqn, config)

    residuals  = solver_variant(
        model, turbulenceModel, ∇p, U_eqn, p_eqn, config; gradU,
        fields=(; mdotf, nueff, omegaU, rDf, divHv),
        output, pref, progress, transpose_stress)

    return residuals
end # end function


function SIMPLE_MRF(
    model, turbulenceModel, ∇p, U_eqn, p_eqn, config; gradU, fields,
    output=VTK(), pref=nothing, progress=true, transpose_stress=true
    )
    
    # Extract model variables and configuration
    (; U, p, Uf, pf) = model.momentum
    (; nu, refFrames) = model.fluid
    mesh = model.domain
    (; solvers, schemes, runtime, hardware, boundaries, postprocess) = config
    check_steady_runtime(model, runtime)
    (; iterations, write_interval,dt) = runtime
    (; backend) = hardware

    dt_host = host_dt(runtime, _get_float(mesh))
    
    postprocess = convert_time_to_iterations(postprocess,model,dt_host,iterations)
    (; mdotf, nueff, omegaU, rDf, divHv) = fields

    outputWriter = initialise_writer(output, model.domain)
    
    @info "Allocating working memory..."

    # Define aux fields 
    gradUT = T(gradU)
    S = StrainRate(gradU, gradUT, U, Uf)

    Hv = VectorField(mesh)
    rD = ScalarField(mesh)
    Uface = FaceView(U; mesh, bcs=boundaries.U, buffer=Uf)
    Hvface = FaceView(Hv; mesh, bcs=boundaries.U, buffer=Uf) # reuses Uf
    div_Hv = Div(mdotf; mesh, result=divHv)

    # Pre-allocate auxiliary variables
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
    flux!(mdotf, Uface)
    continue_flux!(mdotf, model.momentum, mesh, nothing)
    grad!(∇p)
    grad!(gradU) # for the stress term of the first iteration

    transpose_stress && prime_face_nut!(model, boundaries, config)
    update_nueff!(nueff, nu, model.turbulence)

    @info "Starting SIMPLE_MRF loops..."

    bar = _progress_bar(iterations, progress)




    for iteration ∈ 1:iterations
        time = iteration
        clock.time = time

        # Updates the OmegaU source term (function is defined below)
        update_mrf_sources!(omegaU, U, refFrames, config)

        rx, ry, rz = map(s -> s.initial_residual, solve!(U_eqn, -∇p))
        
        # Pressure correction
        inverse_diagonal!(rD, U_eqn.eqn)
        interpolate!(rDf, rD)
        correct_interpolation_periodic(rDf, rD, boundaries.U, config)
        H!(Hv, U_eqn.eqn)
        
        interpolate!(Hvface)


        flux_mrf!(mdotf, Uf, config, refFrames)
        div!(div_Hv)
        
        rp = solve!(p_eqn; reference=pref).initial_residual

        # Preserve the full pressure correction in the face flux; pressure
        # relaxation applies only to the cell velocity correction.
        correct_mass_flux!(
            mdotf, p_eqn.eqn, config;
            previous=boundary_reference(p_eqn), time=time,
            nonorthogonal=p_eqn.correction)

        relax!(p_eqn)
        grad!(∇p)
        correct_velocity!(U, Hv, ∇p, rD)

        turbulence!(turbulenceModel, model, S, p_eqn.presolve, time, config)
        update_nueff!(nueff, nu, model.turbulence)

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
                if refFrames.polar == false
                    save_output(model, outputWriter, iteration, time, config)
                elseif refFrames.polar == true
                    save_output_polar(model, outputWriter, iteration, time, config, refFrames.frames.x0[1], refFrames.frames.rotaxis[1], mask=refFrames.global_mask)
                end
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
            if refFrames.polar == false
                    save_output(model, outputWriter, iteration, time, config)
                elseif refFrames.polar == true
                    save_output_polar(model, outputWriter, iteration, time, config, refFrames.frames.x0[1], refFrames.frames.rotaxis[1], mask=refFrames.global_mask)
                end
            save_postprocessing(postprocess,iteration,time,mesh,outputWriter,config.boundaries)
        end

    end # end for loop
    
    store_flux!(model.momentum, mdotf)
    return (Ux=R_ux, Uy=R_uy, Uz=R_uz, p=R_p)
end

# MRF functions

function update_mrf_sources!(omegaU, U, reference_frames, config)
    mesh = U.mesh
    cells = mesh.cells 

    launch!(_update_mrf_sources!, length(cells), omegaU, U, reference_frames)
end

@kernel function _update_mrf_sources!(omegaU, U, reference_frames)
    cID = @index(Global)

    (; frames, global_mask) = reference_frames
    (; omega, rotaxis) = frames

    if global_mask[cID] != 0
        frameID = Int(global_mask[cID])
        Omega = omega[frameID]*rotaxis[frameID]
        omegaU[cID] = Omega × U[cID]
    end
end

function flux_mrf!(phif::FS, psif::FV, config, reference_frames) where {FS<:FaceScalarField,FV<:FaceVectorField}
    launch!(_flux_mrf!, length(phif), phif, psif, reference_frames, phif.mesh.faces)
end

@kernel function _flux_mrf!(phif, psif, reference_frames, faces)
    i = @index(Global)

    @uniform begin
        (; values) = phif
        (; frames, global_mask) = reference_frames
        (; omega, rotaxis, x0) = frames
    end

    @inbounds begin
        (; area, normal, ownerCells) = faces[i]
        Sf = area * normal
        if global_mask[ownerCells[1]] != 0
            frameID = Int(global_mask[ownerCells[1]])
            Omega = omega[frameID]*rotaxis[frameID]
            r = faces[i].centre - x0[frameID]
            values[i] = (psif[i] ⋅ Sf) - ((Omega × r ⋅ Sf))
        elseif global_mask[ownerCells[2]] != 0
            frameID = Int(global_mask[ownerCells[2]])
            Omega = omega[frameID]*rotaxis[frameID]
            r = faces[i].centre - x0[frameID]
            values[i] = (psif[i] ⋅ Sf) - ((Omega × r ⋅ Sf))
        else
            values[i] = (psif[i] ⋅ Sf)
        end
    end
end

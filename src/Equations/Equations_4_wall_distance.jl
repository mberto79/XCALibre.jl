function Calculate.wall_distance!(method::Poisson, model, walls, config)
    (; iterations) = method
    mesh = model.domain
    is_report_rank(mesh) && @info "Calculating wall distance (Poisson)..."
    (; y) = model.turbulence
    new_config = wall_distance_config(mesh, walls, config)
    (; solvers, schemes, boundaries, runtime) = new_config
    TF = _get_float(mesh)
    clock = Clock(TF) # time 0

    phi = ScalarField(mesh)
    phi_eqn = Equation(-Laplacian(ConstantScalar(1.0), phi) == Source(ConstantScalar(1.0));
        name=:y, mesh, bcs=boundaries.y, schemes=schemes.y, solver=solvers.y, runtime,
        relaxation=Explicit(), clock)
    phiGrad = Grad(phi; mesh, scheme=schemes.y.gradient, bcs=boundaries.y, clock)
    grad!(phiGrad)

    for iteration ∈ 1:iterations
        phi_res = solve!(phi_eqn).initial_residual
        relax!(phi_eqn)
        if phi_res < solvers.y.convergence
            is_report_rank(mesh) && @info "Wall distance converged in $iteration iterations ($phi_res)"
            break
        elseif iteration == iterations
            is_report_rank(mesh) && @info "Wall distance calculation did not converge ($phi_res)"
        end
    end

    # explicit relaxation overwrote ghost phi after the last solve synced it
    sync!(phi, mesh, config)
    grad!(phiGrad)
    normal_distance!(y, phi, phiGrad, config)
    phi_eqn = phiGrad = phi = nothing
    GC.gc()
    new_config
end

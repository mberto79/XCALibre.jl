function Calculate.wall_distance!(method::Poisson, y, mesh, walls, config)
    (; iterations) = method
    is_report_rank(mesh) && @info "Calculating wall distance (Poisson)..."
    new_config = wall_distance_config(mesh, walls, config)
    (; solvers, schemes, boundaries, runtime) = new_config
    TF = value_type(mesh)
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
    exchange!(mesh, phi)
    grad!(phiGrad)
    normal_distance!(y, phi, phiGrad)
    phi_eqn = phiGrad = phi = nothing
    GC.gc()
    new_config
end

"""
    wall_distance!(region, y, method=MeshWave())

Sets `y` to the distance of each cell to the nearest wall of `region` (the patches whose velocity condition is a wall),
now and again after every change of the mesh geometry.
"""
function Calculate.wall_distance!(r::Region, y, method=Calculate.MeshWave())
    m, bcs = region_mesh(r), region_boundaries(r)
    bcs isa NamedTuple && haskey(bcs, :U) || throw(ArgumentError(
        "the wall distance needs the walls of a flow: this region has no conditions on `U`"))
    on_geometry!(r, () -> Calculate.wall_distance!(method, y, m, wall_patches(bcs.U, m), r.numerics))
end

# the wall distance of the region: the field `y` a turbulence model keeps, else one computed once here and shared
function wall_distance(r::Region)
    y = lookup(r, :y)
    y isa ScalarField && field_units(r, :y) == SI.distance && return y
    get!(r.bound, (:wall_distance,)) do
        y = ScalarField(region_mesh(r))
        Calculate.wall_distance!(r, y)
        y
    end
end

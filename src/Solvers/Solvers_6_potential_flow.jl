
potential_condition(bc::Union{AbstractDirichlet,ModelPhysics.TotalPressure}, value) = Dirichlet(bc.patch, value)
potential_condition(bc, value) = connects(bc) ? bc : Zerogradient(bc.patch, value)

# divergence-free velocity from a potential whose conditions follow those of p (fixed p: zero potential, periodic
# stays periodic, else zero gradient); `from_rest` corrects the flux of the velocity conditions only, else the
# current velocity is projected (a non-gradient remainder stays as spurious circulation)
function potential_flow!(
    model, config; ncorrectors=0, pref=nothing, time=0, petsc_options="", from_rest=true)
    ncorrectors >= 0 || throw(ArgumentError("ncorrectors must be non-negative"))

    mesh = model.domain
    (; U, Uf) = model.flow
    (; schemes, solvers) = config
    boundaries = specialise(config.boundaries, (; model.flow.U), model.domain)
    TF = value_type(mesh)
    time_value = TF(time)

    potential_BCs = map(boundaries.p) do bc
        potential_condition(bc, zero(TF))
    end

    Phi = ScalarField(mesh)
    divphi = ScalarField(mesh)
    phif = FaceScalarField(mesh)
    unit_flux = ConstantScalar(one(TF))
    clock = Clock(TF; time=time_value)
    gradPhi = Grad(Phi, schemes.p; mesh, bcs=potential_BCs, clock)
    Phi_eqn = Equation(-Laplacian(unit_flux, Phi) == -Source(divphi);
        name=:Phi, mesh, bcs=potential_BCs, schemes=schemes.p, solver=solvers.p,
        relaxation=nothing, correctors=ncorrectors, grad=gradPhi, clock, petsc_options)

    if from_rest # the initial flux comes from the boundary conditions only
        fill!(U.x.values, zero(TF)); fill!(U.y.values, zero(TF)); fill!(U.z.values, zero(TF))
    end
    # nothing has run before this call, so a distributed U still has unset ghosts
    exchange!(mesh, U)
    flux!(phif, FaceView(U; mesh, bcs=boundaries.U, buffer=Uf, clock=Clock(TF; time=time_value)))
    div!(Div(phif; mesh, result=divphi))

    has_fixed_potential = any(bc -> bc isa Dirichlet, potential_BCs)
    reference = isnothing(pref) && !has_fixed_potential ? zero(TF) : pref
    residual = solve!(Phi_eqn; reference).initial_residual
    add_flux!(phif, Phi_eqn; fixed=boundaries.U)
    reconstruct!(Reconstruction(mesh), U, phif)
    interpolate!(mesh, Uf, U, boundaries.U, time_value)

    return (; residual, flux=phif, potential=Phi)
end

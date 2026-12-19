export potential_flow!

_potential_boundary(bc::AbstractDirichlet, value) = Dirichlet(bc.patch, value)
_potential_boundary(bc::Periodic, value) = bc
_potential_boundary(bc::PeriodicParent, value) = bc
_potential_boundary(bc, value) = Zerogradient(bc.patch, value)

"""
    potential_flow!(model, config; ncorrectors=0, pref=nothing, time=0, petsc_options="", from_rest=true)

Set the velocity to a divergence-free potential-flow field. With `from_rest=true` (default) the
internal velocity is first set to zero, so the face flux to be corrected comes from the velocity
boundary conditions only; with `from_rest=false` the current velocity field is projected. A
nonzero initial field that is not a discrete gradient (a uniform field on a non-orthogonal mesh,
for instance) keeps a solenoidal part after the projection, which shows up as spurious
circulation, notably in enclosed or near-stagnant regions. Velocity-potential
boundary conditions are inferred from pressure: fixed pressure becomes fixed
zero potential, periodic patches remain periodic, and other patches use zero
normal gradient.

The corrected face-volume flux is returned with the residual of the last potential solve, taken
before that solve.
"""
function potential_flow!(
    model, config; ncorrectors=0, pref=nothing, time=0, petsc_options="", from_rest=true)
    ncorrectors >= 0 || throw(ArgumentError("ncorrectors must be non-negative"))

    mesh = model.domain
    (; U, Uf) = model.momentum
    (; schemes, solvers) = config
    boundaries = specialise(config.boundaries, (; model.momentum.U), model.domain)
    (; backend) = config.hardware
    TF = value_type(mesh)
    time_value = TF(time)

    potential_BCs = map(boundaries.p) do bc
        _potential_boundary(bc, zero(TF))
    end
    potential_boundaries = (; boundaries..., p=potential_BCs)
    potential_config = @set config.boundaries = potential_boundaries

    Phi = ScalarField(mesh)
    divphi = ScalarField(mesh)
    phif = FaceScalarField(mesh)
    unit_flux = ConstantScalar(one(TF))
    clock = Clock(TF; time=time_value)
    gradPhi = Grad(Phi, schemes.p; mesh, bcs=potential_BCs, clock)
    Phi_eqn = Equation(-Laplacian(unit_flux, Phi) == -Source(divphi);
        name=:Phi, mesh, bcs=potential_BCs, schemes=schemes.p, solver=solvers.p, runtime=config.runtime,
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
    correct_mass_flux!(phif, Phi_eqn, potential_config)
    moments = KernelAbstractions.allocate(backend, TF, length(mesh.cells), 9)
    reconstruct!(mesh, U, phif, moments)
    # a ghost cell has only part of its face list, so its reconstructed value is local-only
    exchange!(mesh, U)
    interpolate!(mesh, Uf, U)
    correct_boundaries!(mesh, Uf, U, boundaries.U, time_value, potential_config)

    return (; residual, flux=phif, potential=Phi)
end

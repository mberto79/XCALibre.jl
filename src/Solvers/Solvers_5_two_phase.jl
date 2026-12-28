# NEW SECTION: what VOFPISO and DriftFluxPISO share: the transport of the volume fraction, the momentum of the mixture and p_rgh

const TwoPhasePISO = Union{VOFPISO,DriftFluxPISO}
built_on(::Type{<:TwoPhasePISO}) = :flow
slots(::Type{<:TwoPhasePISO}) = (BeforeFlow(), AfterPhase(), AfterCorrection(), AfterFlow())
supports(::Type{<:TwoPhasePISO}, ::SteadyState) = false

phase_densities(material) = map(phase -> phase.rho, values(params(material).phases)) # alpha is the fraction of the first phase

_sum_jumps(J, ::Nothing) = J
_sum_jumps(J, K) = J + K

# the momentum and pressure equations of the mixture whose fraction `α_eqn` moves; `source`: of the momentum equation;
# `surface_force`: a face jump the pressure balances with gravity
function mixture_setup(algorithm, state, α_eqn, ∇alpha; gradU=velocity_gradient(state.region, state.model.flow), source=0, surface_force=nothing)
    (; model, config, region) = state
    moving_frame(region) && throw(ArgumentError("$(nameof(typeof(algorithm))) takes no rotating zone: the transport " *
        "of the volume fraction in a moving frame is not verified; use PISO for a single-phase flow"))
    (; boundaries) = config
    (; U, Uf, p, alpha, alphaf, p_rgh, p_rghf, phif, mdotf, gh, ghf) = model.flow
    (; rho, nu) = model.material
    flow = params(model.flow)
    mesh = model.domain
    g = checked_gravity(mesh, flow.gravity)
    ρ1, ρ2 = phase_densities(model.material)
    TF = value_type(mesh)

    ∇p_rgh = bind!(region, grad(p_rgh; buffer=p_rghf))
    grad!(∇p_rgh)
    flow_restart_data!(region, phif, ∇p_rgh, gradU)
    on_geometry!(region, () -> (head!(gh, g, mesh.cell_centre); head!(ghf, g, mesh.faces.centre)))

    face() = FaceScalarField(mesh)
    share!(region, :alpha_flux, α_eqn.method.fluxes) # the volume flux of each phase, read by the energy model
    beta_flux = share!(region, :beta_flux, face())

    mueff = face() # zero until the first viscosity update
    stress = viscous_stress(state, mueff, U, cell_mueff(rho, nu, model.turbulence))
    U_eqn = Equation(Time(rho, U) + Divergence(mdotf, U) - stress == source; region)
    m = Elimination(U_eqn; region, flux=phif, memory=face_memory(algorithm, model))

    # the face jump p_rgh balances: Δp_rgh + gh_f Δρ + the forces of the phases; at rest it is zero on every face.
    # Across a connection it is p, not p_rgh, that is periodic: gh of the cell across is off by g⋅shift
    # ρ = ρ₁α + ρ₂(1 - α): Δρ from α, whose face values interpolate as those of p_rgh
    Δp, Δα = FaceJump(∇p_rgh), FaceJump(alpha, alphaf)
    body = _sum_jumps((ρ1 - ρ2)*(ghf*Δα), surface_force) + ShiftJump(rho, g)
    Ψ = Grad(Δp + body; region, scheme=LeastSquares(), bcs=boundaries.p_rgh)

    div_ϕ = Div(phif; mesh)
    p_eqn = Equation(-Laplacian(m.rf, p_rgh) == -Source(div_ϕ.result);
        region, relaxation=nothing, correctors=algorithm.ncorrectors, grad=Ψ)
    balanced = isnothing(p_eqn.method.correction) ? Δp + body : corrected(Ψ)
    correction = something(p_eqn.method.correction, zero(TF))

    Uface = FaceView(U; region, bcs=boundaries.U, buffer=Uf)
    (; model, config, U, p, p_rgh, phif, mdotf, beta_flux, nueff=face(), mueff, m, α_eqn, ∇alpha, gradU, ∇p_rgh,
        U_eqn, p_eqn, div_ϕ, Uface, jumps=(; pressure=Δp, body, balanced), correction,
        body_flux=face(), face_force=face(), force=VectorField(mesh), reconstruction=Reconstruction(mesh; region))
end
derived!(solver::Bound{<:TwoPhasePISO}) = update_effective_viscosity!(solver.model, solver.nueff, solver.mueff)

# the mass flux and effective viscosity are made after the first alpha step, from the mixture of the new alpha
function start!(solver::Bound{<:TwoPhasePISO})
    (; phif, gradU, Uface, ∇alpha) = solver
    grad!(∇alpha) # alphaf
    update_models!(solver, AfterPhase()) # the mixture of the start-up alpha, before the models that read it
    flux!(phif, Uface)
    foreach(ModelPhysics.diffusivity!, solver.models)
    grad!(gradU) # for the stress term of the first time step
end

# the volume fraction, carried by the mixture and by the relative motion of the phases within its bounds, and its face values
function advance_alpha!((; model, region, phif, beta_flux, α_eqn, ∇alpha))
    (; alpha, alphaf) = model.flow
    advance!(α_eqn)
    @. beta_flux = phif - α_eqn.method.fluxes
    grad!(∇alpha)
    carried_fraction!(region, alphaf, alpha, phif, ∇alpha)
end
# the volume fraction on the faces, as the mixture carries it
carried_fraction!(region, alphaf, alpha, phif, ∇alpha) = interpolate!(region, alphaf, alpha, TVD(VanLeer()), phif; grad=∇alpha)

# ρ₁ αϕ + ρ₂ (1 - α)ϕ, of the fluxes that moved α, so that ρ and ρU of the mixture are carried by one mass flux
function mass_flux!((; model, mdotf, phif, α_eqn))
    ρ1, ρ2 = phase_densities(model.material)
    αϕ = α_eqn.method.fluxes
    @. mdotf = αϕ*(ρ1 - ρ2) + phif*ρ2
end

# a PISO step of the mixture: `U` predicted with the forces on the faces, then `inner_loops` corrections with `p_rgh`
function piso_step!(solver)
    (; model, p, p_rgh, m, gradU, ∇p_rgh, U_eqn, p_eqn, jumps, face_force, force, reconstruction) = solver
    isnothing(p_eqn.method.correction) || grad!(p_eqn.method.grad) # Ψ of this step's ρ, α and forces
    face_term!(model.domain, face_force, jump_flux, jumps.balanced) # A_f ∂J/∂n
    reconstruct!(reconstruction, force, face_force)
    solve!(U_eqn, -Source(force))
    eliminate!(m)
    foreach(_ -> correct_pressure!(solver), 1:solver.params.inner_loops)

    grad!(gradU) # read by the models and the next momentum solve; its face values are momentum.Uf
    grad!(∇p_rgh) # p_rghf: face values of the step's p_rgh
    @. p = p_rgh + model.material.rho*model.flow.gh
end

# a corrector whose forces act on the faces with the pressure: U takes their reconstruction in the cells
function correct_pressure!(solver::Bound{<:TwoPhasePISO})
    (; model, config, U, phif, m, p_eqn, div_ϕ, jumps, correction, body_flux, face_force, force, reconstruction) = solver
    mesh, rf = model.domain, m.rf
    flux!(phif, m)
    face_term!(mesh, body_flux, jump_flux, jumps.body) # -r_f A_f ∂J/∂n of the body forces
    @. body_flux = -body_flux*rf
    @. phif = phif + body_flux
    div!(div_ϕ)
    solve!(p_eqn; reference=solver.params.pref)
    add_flux!(phif, p_eqn; fixed=config.boundaries.U)

    face_term!(mesh, face_force, jump_flux, jumps.pressure) # the face force per r_f that made the flux
    @. face_force = (body_flux - (face_force*rf + correction))/(rf + eps(eltype(rf.values)))
    reconstruct!(reconstruction, force, face_force)
    @. U = m.H + m.r*force
end

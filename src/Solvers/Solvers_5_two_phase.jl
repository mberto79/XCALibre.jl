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
    (; U, Uf, p, alpha, alphaf, p_rgh, p_rghf, phif, mdotf, gh, ghf) = model.flow
    (; rho, nu) = model.material
    mesh = model.domain
    g = checked_gravity(mesh, params(model.flow).gravity)
    ρ1, ρ2 = phase_densities(model.material)
    flow_restart_data!(region, phif, gradU)
    on_geometry!(region, () -> (@. gh = g ⋅ mesh.cells.centre; @. ghf = g ⋅ mesh.faces.centre))

    alphaface = bind!(region, face(alpha, TVD(VanLeer()); flux=phif, grad=∇alpha, buffer=alphaf)) # as the mixture carries it
    on_faces() = FaceScalarField(mesh)
    share!(region, :alpha_flux, α_eqn.method.fluxes) # the volume flux of each phase, read by the energy model
    beta_flux = share!(region, :beta_flux, on_faces())

    mueff = on_faces() # zero until the first viscosity update
    stress = viscous_stress(state, mueff, U, cell_mueff(rho, nu, model.turbulence))
    U_eqn = Equation(Time(rho, U) + Divergence(mdotf, U) - stress == source; region)
    m = Elimination(U_eqn; region, flux=phif, memory=face_memory(algorithm, model))

    # what acts on the faces with p_rgh: Δp_rgh + gh_f Δρ + the forces of the phases, zero on every face of a mixture at rest.
    # Across a connection it is p, not p_rgh, that is periodic: gh of the cell across is off by g⋅shift
    # ρ = ρ₁α + ρ₂(1 - α): Δρ from α, whose face values interpolate as those of p_rgh
    pface = bind!(region, face(p_rgh; buffer=p_rghf))
    body = balanced_by(_sum_jumps((ρ1 - ρ2)*(ghf*FaceJump(alpha, alphaf)), surface_force) + ShiftJump(rho, g), p_rgh; region)
    driving = FaceJump(pface) + body
    Ψ = Grad(driving; region, scheme=LeastSquares(), bcs=config.boundaries.p_rgh)

    div_ϕ = bind!(region, div(phif))
    p_eqn = Equation(-Laplacian(m.rf, p_rgh) == -Source(div_ϕ.result);
        region, relaxation=nothing, correctors=algorithm.ncorrectors, grad=Ψ)
    corrects = !isnothing(p_eqn.method.correction)

    ϕ_H = on_faces()
    Uface = bind!(region, face(U; buffer=Uf))
    (; model, config, U, p, p_rgh, phif, ϕ_H, mdotf, beta_flux, nueff=on_faces(), mueff, m, α_eqn, ∇alpha, alphaface, gradU, pface,
        U_eqn, p_eqn, corrects, div_ϕ, Uface, ∂J∂n=NormalGradient(corrects ? corrected(Ψ) : driving; region, bcs=config.boundaries.p_rgh), ∂body∂n=NormalGradient(body; region),
        added=@field((phif - ϕ_H)/max(m.rf, $(floatmin(float_type(mesh))))), force=VectorField(mesh), reconstruction=Reconstruction(mesh; region))
end
derived!(solver::Bound{<:TwoPhasePISO}) = update_effective_viscosity!(solver.model, solver.nueff, solver.mueff)

# the mass flux and effective viscosity are made after the first alpha step, from the mixture of the new alpha
function start!(solver::Bound{<:TwoPhasePISO})
    (; phif, gradU, Uface, ∇alpha, pface) = solver
    grad!(∇alpha) # alphaf
    interpolate!(pface)
    update_models!(solver, AfterPhase()) # the mixture of the start-up alpha, before the models that read it
    flux!(phif, Uface)
    foreach(ModelPhysics.diffusivity!, solver.models)
    grad!(gradU) # for the stress term of the first time step
end

# the volume fraction, carried by the mixture and by the relative motion of the phases within its bounds, and its face values
function advance_alpha!((; phif, beta_flux, α_eqn, ∇alpha, alphaface))
    advance!(α_eqn)
    @. beta_flux = phif - α_eqn.method.fluxes
    grad!(∇alpha)
    interpolate!(alphaface)
end

# ρ₁ αϕ + ρ₂ (1 - α)ϕ, of the fluxes that moved α, so that ρ and ρU of the mixture are carried by one mass flux
function mass_flux!((; model, mdotf, phif, α_eqn))
    ρ1, ρ2 = phase_densities(model.material)
    αϕ = α_eqn.method.fluxes
    @. mdotf = αϕ*(ρ1 - ρ2) + phif*ρ2
end

# a PISO step of the mixture: `U` predicted with the forces on the faces, then `inner_loops` corrections with `p_rgh`
function piso_step!(solver)
    (; model, p, p_rgh, m, gradU, pface, U_eqn, p_eqn, corrects, ∂J∂n, force, reconstruction) = solver
    corrects ? grad!(p_eqn.method.grad) : boundary_values!(pface) # of this step's ρ, α, forces and conditions
    reconstruct!(reconstruction, force, ∂J∂n)
    solve!(U_eqn, -Source(force))
    eliminate!(m)
    foreach(_ -> correct_pressure!(solver), 1:solver.params.inner_loops)

    grad!(gradU) # read by the models and the next momentum solve; its face values are momentum.Uf
    interpolate!(pface)
    @. p = p_rgh + model.material.rho*model.flow.gh
end

# a corrector whose forces act on the faces with the pressure: U takes in the cells what they add to the flux of H/a_P, per r_f
function correct_pressure!(solver::Bound{<:TwoPhasePISO})
    (; U, phif, ϕ_H, m, p_eqn, div_ϕ, ∂body∂n, added, force, reconstruction) = solver
    flux!(ϕ_H, m)
    @. phif = ϕ_H - m.rf*∂body∂n
    div!(div_ϕ)
    solve!(p_eqn; reference=solver.params.pref)
    add_flux!(phif, p_eqn)
    reconstruct!(reconstruction, force, added)
    @. U = m.H + m.r*force
end

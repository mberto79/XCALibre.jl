export VOFPISO

"""
    VOFPISO(; ncorrectors=0, pref=nothing, inner_loops=3, cAlpha=1.0, max_interface_courant=0.5, flux_memory=nothing)

Transient two-phase flow (`VOF` or `DriftFlux`): the volume fraction by MULES, then a PISO step for `U` and `p_rgh`.
`ncorrectors`, `pref`, `inner_loops`, `flux_memory`: as in [`PISO`](@ref); `cAlpha`: interface compression of a VOF flow;
`max_interface_courant`: the Courant number an `Adaptive` step aims at in the cells of the interface.
"""
@kwdef struct VOFPISO{P,T,C,Y<:Union{Nothing,FluxMemory}} <: AbstractAlgorithm
    pref::P = nothing
    inner_loops::Int = 3
    ncorrectors::Int = 0
    cAlpha::T = 1.0
    max_interface_courant::C = 0.5
    flux_memory::Y = nothing
end

built_on(::Type{<:VOFPISO}) = :flow
accepts(::Type{<:VOFPISO}, flow) = flow isa AbstractMultiphase
slots(::Type{<:VOFPISO}) = (BeforeFlow(), AfterPhase(), AfterCorrection(), AfterFlow())
default_algorithm(::AbstractMultiphase, ::Transient) = VOFPISO()
supports(::Type{<:VOFPISO}, ::SteadyState) = false

# NEW SECTION: the relative motion of the phases

"""
    relative_motion(flow, algorithm, state, ∇U, ∇α)

How the phases of a two-phase `flow` move relative to each other: `SharpInterface` for `VOF`, `Drift` for `DriftFlux`. The
algorithm is the same for both, and composes what each supplies:

- `alpha_bounds(R)`: the bounds of α; `update_motion!(R, solver)`: the relative motion, before α moves.
- `relative_flux!(ϕ_r, R, solver)`: the flux of α by the motion of the phases relative to each other.
- `mass_flux!(F, R, solver)`: the mass flux of the mixture, after α moved.
- `phase_forces!(R, solver)`: the forces of the new α; `momentum_sources(R)` those of the momentum equation and
  `force_jump(R, Δα)` those the pressure balances on the faces, a face jump or `nothing`.
- `finish_pass!(R)`: the end of a pass.
"""
abstract type RelativeMotion end
finish_pass!(::RelativeMotion) = nothing
momentum_sources(::RelativeMotion) = 0
force_jump(::RelativeMotion, Δα) = nothing

_sum_jumps(J, ::Nothing) = J
_sum_jumps(J, K) = J + K

# NEW SECTION: setup

function setup(algorithm::VOFPISO, state)
    (; model, config, region) = state
    moving_frame(region) && throw(ArgumentError("VOFPISO takes no rotating zone: the interface " *
        "transport in a moving frame is not verified; use PISO for a single-phase flow"))
    (; solvers, schemes, boundaries) = config
    (; U, Uf, p, alpha, alphaf, p_rgh, p_rghf, mdotf, rhoPhi, gh, ghf) = model.flow
    (; rho, nu) = model.material
    flow = params(model.flow)
    g = flow.gravity
    ρ1, ρ2 = map(phase -> phase.rho, values(params(model.material).phases)) # alpha is the fraction of the first phase
    mesh = model.domain
    TF = value_type(mesh)

    bindings, ∇p_rgh, gradU = flow_bindings(state, (; U, p_rgh); pf=p_rghf)
    grad!(∇p_rgh)
    flow_restart_data!(region, mdotf, ∇p_rgh, gradU)
    on_geometry!(region, () -> (head!(gh, g, mesh.cell_centre); head!(ghf, g, mesh.faces.centre)))
    ∇alpha = kept!(bind!(bindings, grad(alpha; buffer=alphaf)))
    motion = relative_motion(flow, algorithm, state, gradU, ∇alpha)

    face() = FaceScalarField(mesh)
    ϕ_r = face()
    α_eqn = Equation(Time(alpha) + Divergence(mdotf, alpha; scheme=Bounded(TVD(VanLeer()))) + FaceFlux(ϕ_r, alpha) == 0;
        name=:alpha, region, bcs=boundaries.alpha, schemes=schemes.alpha, integrator=FEuler(), bounds=FluxCorrected(alpha_bounds(motion)), bindings)
    share!(region, :alpha_flux, α_eqn.method.fluxes) # the volume flux of each phase, read by the energy model
    beta_flux = share!(region, :beta_flux, face())

    mueff = face() # zero until the first viscosity update
    U_eqn = Equation(Time(rho, U) + Divergence(rhoPhi, U) - viscous_stress(state, mueff, U, cell_mueff(rho, nu, model.turbulence))
            == momentum_sources(motion);
        name=:U, region, bcs=boundaries.U, schemes=schemes.U, solver=solvers.U, bindings)
    m = Elimination(U_eqn; region, flux=mdotf, memory=face_memory(algorithm, model))

    # the face jump p_rgh balances: Δp_rgh + gh_f Δρ + the forces of the phases; at rest it is zero on every face.
    # Across a connection it is p, not p_rgh, that is periodic: gh of the cell across is off by g⋅shift
    # ρ = ρ₁α + ρ₂(1 - α): Δρ from α, whose face values interpolate as those of p_rgh
    Δp, Δα = FaceJump(∇p_rgh), FaceJump(alpha, alphaf)
    body = _sum_jumps((ρ1 - ρ2)*(ghf*Δα), force_jump(motion, Δα)) + ShiftJump(rho, g)
    Ψ = Grad(Δp + body; region, scheme=LeastSquares(), bcs=boundaries.p_rgh)

    div_ϕ = Div(mdotf; mesh)
    p_eqn = Equation(-Laplacian(m.rf, p_rgh) == -Source(div_ϕ.result);
        name=:p_rgh, region, bcs=boundaries.p_rgh, schemes=schemes.p_rgh, solver=solvers.p_rgh,
        relaxation=nothing, correctors=algorithm.ncorrectors, grad=Ψ)
    balanced = isnothing(p_eqn.method.correction) ? Δp + body : corrected(Ψ)
    correction = something(p_eqn.method.correction, zero(TF))

    Uface = FaceView(U; region, bcs=boundaries.U, buffer=Uf)
    (; model, config, U, p, p_rgh, mdotf, rhoPhi, beta_flux, nueff=face(), mueff, m, α_eqn, ϕ_r, motion, ∇alpha, gradU, ∇p_rgh,
        U_eqn, p_eqn, div_ϕ, Uface, jumps=(; pressure=Δp, body, balanced), correction,
        body_flux=face(), face_force=face(), force=VectorField(mesh), moments=(SymmetricTensorField(mesh), VectorField(mesh)))
end
courant_criteria(s::Bound{<:VOFPISO}) = (ConvectiveCo(), InterfaceCo(s.model.flow.alpha, s.mdotf, s.params.max_interface_courant))

derived!(solver::Bound{<:VOFPISO}) = update_effective_viscosity!(solver.model, solver.nueff, solver.mueff)

# the mass flux and effective viscosity are made after the first alpha step, from the mixture of the new alpha
function start!(solver::Bound{<:VOFPISO})
    (; model, config, mdotf, gradU, Uface, ∇alpha) = solver
    flux!(mdotf, Uface)
    grad!(∇alpha) # alphaf
    update_models!(solver, AfterPhase()) # the mixture of the start-up alpha, before the models that read it
    prime_face_nut!(model, config.boundaries, solver.region.clock.time)
    foreach(ModelPhysics.diffusivity!, solver.models)
    grad!(gradU) # for the stress term of the first time step
end

# NEW SECTION: one pass

function iterate!(solver::Bound{<:VOFPISO})
    (; model, p, p_rgh, rhoPhi, m, motion, gradU, ∇p_rgh, U_eqn, p_eqn, jumps, face_force, moments) = solver
    mesh = model.domain
    grad!(solver.∇alpha)
    update_motion!(motion, solver)
    advance_alpha!(solver)
    update_models!(solver, AfterPhase()) # the material's mixture of the new alpha first
    derived!(solver)
    mass_flux!(rhoPhi, motion, solver)
    phase_forces!(motion, solver)

    isnothing(p_eqn.method.correction) || grad!(p_eqn.method.grad) # Ψ of this step's ρ, α and forces
    face_term!(mesh, face_force, jump_flux, jumps.balanced) # A_f ∂J/∂n
    reconstruct!(mesh, ∇p_rgh.result, face_force, moments)
    solve!(U_eqn, -∇p_rgh)
    eliminate!(m)
    foreach(_ -> correct_pressure!(solver), 1:solver.params.inner_loops)

    grad!(gradU) # read by the models and the next momentum solve; its face values are momentum.Uf
    grad!(∇p_rgh) # p_rghf: face values of the step's p_rgh
    @. p = p_rgh + model.material.rho*model.flow.gh
    finish_pass!(motion)
end

# a corrector whose forces act on the faces with the pressure: U takes their reconstruction in the cells
function correct_pressure!(solver::Bound{<:VOFPISO})
    (; model, config, U, mdotf, m, p_eqn, div_ϕ, jumps, correction, body_flux, face_force, force, moments) = solver
    mesh, rf = model.domain, m.rf
    flux!(mdotf, m)
    face_term!(mesh, body_flux, jump_flux, jumps.body) # -r_f A_f ∂J/∂n of the body forces
    @. body_flux = -body_flux*rf
    @. mdotf = mdotf + body_flux
    div!(div_ϕ)
    solve!(p_eqn; reference=solver.params.pref)
    add_flux!(mdotf, p_eqn; fixed=config.boundaries.U)

    face_term!(mesh, face_force, jump_flux, jumps.pressure) # the face force per r_f that made the flux
    @. face_force = (body_flux - (face_force*rf + correction))/(rf + eps(eltype(rf.values)))
    reconstruct!(mesh, force, face_force, moments)
    @. U = m.H + m.r*force
end

# the volume fraction, carried by the mixture and by the relative motion of the phases within its bounds, and its face values
function advance_alpha!(solver)
    (; mdotf, α_eqn, ϕ_r, ∇alpha, motion) = solver
    relative_flux!(ϕ_r, motion, solver)
    advance!(α_eqn)
    @. solver.beta_flux = mdotf - α_eqn.method.fluxes
    grad!(∇alpha)
    carried_fraction!(solver)
end

# the volume fraction on the faces, as the mixture carries it
function carried_fraction!((; model, config, mdotf, ∇alpha, region))
    (; alpha, alphaf) = model.flow
    interpolate!(model.domain, alphaf, alpha, TVD(VanLeer()), mdotf, config.boundaries.alpha, region.clock.time; grad=∇alpha)
end

# the hydrostatic head g⋅x at the points x (cell or face centres)
head!(gh, g, x) = (gh.values .= dot.(Ref(g), x); gh)

# NEW SECTION: interface Courant number ½Σ|ṁf|/V in cells near the interface, held to max_alpha_courant

struct InterfaceCo{A,F,T} <: FluxCourant
    alpha::A
    mdotf::F
    target::T
end
Adapt.@adapt_structure InterfaceCo

target_courant(c::InterfaceCo, mode) = c.target
@inline face_flux(c::InterfaceCo, fID) = abs(c.mdotf[fID])
@inline cell_weight(c::InterfaceCo, cID) = nearInterface(c.alpha[cID])

@inline nearInterface(alpha) = ifelse((alpha > 0.01) & (alpha < 0.99), one(alpha), zero(alpha))

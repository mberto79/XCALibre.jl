export VOFPISO

# two-phase VOF or drift-flux flow: MULES for alpha, then a p_rgh PISO step
@kwdef struct VOFPISO{P,T} <: AbstractAlgorithm
    pref::P = nothing
    inner_loops::Int = 3
    ncorrectors::Int = 0
    cAlpha::T = 1.0 # interface compression (MULES) of a VOF flow
end

built_on(::Type{<:VOFPISO}) = :flow
accepts(::Type{<:VOFPISO}, flow) = flow isa AbstractMultiphase
slots(::Type{<:VOFPISO}) = (BeforeFlow(), AfterPhase(), AfterFlow())
default_algorithm(::AbstractMultiphase, ::Transient) = VOFPISO()

multiphase_extras(::VOF, mesh) = ()

# the MULES compression of the interface: a VOF flow's, none across a drift-flux mixture
interface_compression(::VOF, algorithm) = algorithm.cAlpha
interface_compression(::DriftFlux, algorithm) = 0

function multiphase_extras(::DriftFlux, mesh)
    div_slip_momentum = VectorField(mesh)
    return (div_slip_momentum,)
end

function setup(algorithm::VOFPISO, state)
    (; model, config) = state
    moving_frame(state.region) && throw(ArgumentError("VOFPISO takes no rotating zone: the interface " *
        "transport in a moving frame is not verified; use PISO for a single-phase flow"))
    (; solvers, schemes, runtime, boundaries) = config
    (; U, p) = model.flow
    (; alpha, alphaf, p_rgh, p_rghf) = model.flow
    (; rho, nu) = model.material
    mp_model = params(model.flow)
    phases = values(params(model.material).phases)
    main, secondary = 1, 2 # alpha is the fraction of the first phase
    mesh = model.domain
    TF = value_type(mesh)

    bindings, ∇p_rgh, gradU = flow_bindings(state, (; U, p_rgh); pf=p_rghf)
    grad!(∇p_rgh)

    mdotf = model.flow.mdotf
    flow_restart_data!(state.region, mdotf, ∇p_rgh, gradU)
    rhoPhi = FaceScalarField(mesh)
    rDf = FaceScalarField(mesh)
    initialise!(rDf, 1.0)
    nueff = FaceScalarField(mesh)
    mueff = FaceScalarField(mesh) # zero until the first viscosity update
    divHv = ScalarField(mesh)
    phi_gf = FaceScalarField(mesh)
    extra_models = multiphase_extras(mp_model, mesh)

    mules = (
        alpha0        = old(alpha), # MULES starts from it on every pass
        sources       = field_sources(state.region, :alpha, alpha),
        div_alpha     = ScalarField(mesh),
        div_mdotf     = ScalarField(mesh),
        alpha_fluxf   = FaceScalarField(mesh),
        alphaf_upwind = FaceScalarField(mesh),
        alphaf_HO     = FaceScalarField(mesh),
        phiLf         = FaceScalarField(mesh),
        phiAf         = FaceScalarField(mesh),
        Pplus         = ScalarField(mesh),
        Pminus        = ScalarField(mesh),
        alpha_star    = ScalarField(mesh),
        Rplus         = ScalarField(mesh),
        Rminus        = ScalarField(mesh),
        alphaMaxLocal = ScalarField(mesh),
        alphaMinLocal = ScalarField(mesh),
    )

    (; gh, ghf) = model.flow
    g = mp_model.gravity
    check_shift_perpendicular(boundaries.p_rgh, g, "gravity") # g·h of a parent face serves both faces of its pair
    on_geometry!(state.region, () -> (head!(gh, g, mesh.cell_centre); head!(ghf, g, mesh.faces.centre)))


    U_terms = Time(rho, U) + Divergence(rhoPhi, U) -
        viscous_stress(state, mueff, U, cell_mueff(rho, nu, model.turbulence))
    U_eqn = Equation(mp_model isa DriftFlux ? U_terms == -Source(extra_models[1]) : U_terms == 0;
        name=:U, region=state.region, bcs=boundaries.U, schemes=schemes.U, solver=solvers.U, runtime,
        bindings)

    sigma = mp_model isa VOF ? params(model.material).sigma : zero(TF)
    kappaf = mp_model isa VOF ? FaceScalarField(mesh) : ConstantScalar(zero(TF))
    # the face jump p_rgh balances: Δp_rgh + gh_f Δρ + σκ_f Δα (κ = ∇⋅n̂, n̂ along ∇α); at rest it is zero on every face
    # ρ = ρ₁α + ρ₂(1 - α): Δρ from α, whose face values interpolate as those of p_rgh
    p_jump = FaceJump(∇p_rgh)
    Δρ = phases[main].rho - phases[secondary].rho
    body_jump = Δρ*(ghf*FaceJump(alpha, alphaf)) + sigma*(kappaf*FaceJump(alpha, alphaf))
    Ψ = Grad(p_jump + body_jump; region=state.region, scheme=LeastSquares(), bcs=boundaries.p_rgh)

    # p_rgh takes the pressure schemes; it is not under-relaxed
    p_eqn = Equation(-Laplacian(rDf, p_rgh) == -Source(divHv);
        name=:p_rgh, region=state.region, bcs=boundaries.p_rgh, schemes=schemes.p, solver=solvers.p_rgh, runtime,
        relaxation=nothing, correctors=algorithm.ncorrectors, grad=Ψ)

    div_Hv = Div(mdotf; mesh, result=divHv)
    S = StrainRate(gradU, transpose(gradU), U)

    # Aux fields for discretisation consistency
    ∇p_rghf_deconstructed = FaceScalarField(mesh)
    ∇p_rghf_reconstructed = VectorField(mesh)
    pressure_force_face   = FaceScalarField(mesh)
    moments = (SymmetricTensorField(mesh), VectorField(mesh))

    rho1_val = phases[main].rho
    rho2_val = phases[secondary].rho
    mu1_val  = dynamic_viscosity(phases[main])

    rho1f = FaceScalarField(mesh); initialise!(rho1f, rho1_val)
    rho2f = FaceScalarField(mesh); initialise!(rho2f, rho2_val)

    ∇alpha  = Grad(alpha, schemes.alpha; region=state.region, bcs=boundaries.alpha, buffer=alphaf)
    ∇alphaf = FaceVectorField(mesh)
    balanced = isnothing(p_eqn.correction) ? p_jump + body_jump : corrected(Ψ)
    correction = something(p_eqn.correction, zero(TF))

    mixture = if mp_model isa DriftFlux
        diameter = mp_model.diameter
        tau_d = (rho2_val * diameter^2) / (18.0 * mu1_val + eps()) # assumes constant values for now
        Ur, Urf = VectorField(mesh), FaceVectorField(mesh)
        restart_data!(state.region, :Ur, Ur) # the drift velocity of the step before
        (; div_slip_momentum=extra_models[1], Sc_t=0.7, g_vec=g, diameter,
            tau_d_field=ConstantScalar(tau_d), U_prev=VectorField(mesh), DUmDt=VectorField(mesh),
            Ur, Urf, ∇Ur=Grad(Ur; region=state.region, bcs=Prefilled(), buffer=Urf),
            Urdotf=FaceScalarField(mesh), alphaf_drift=FaceScalarField(mesh),
            ∇U=Grad(U; region=state.region, scheme=schemes.U.gradient, bcs=boundaries.U))
    else
        nothing
    end
    C_alpha = TF(interface_compression(mp_model, algorithm))
    vof = if mp_model isa VOF
        (; nhatf_prep=FaceVectorField(mesh), kappa=ScalarField(mesh), grad_alpha_mag=ScalarField(mesh))
    else
        nothing
    end
    phirf  = FaceScalarField(mesh)
    Hv     = VectorField(mesh)
    Uface  = FaceView(U; region=state.region, bcs=boundaries.U, buffer=model.flow.Uf)
    Hvface = FaceView(Hv; region=state.region, bcs=boundaries.U)
    rD     = ScalarField(mesh)

    (; model, config, mp_model, U, p, mdotf, rhoPhi, rDf, nueff, mueff,
        divHv, phi_gf, mules, gh, ghf, gradU, U_eqn, p_eqn, ∇p_rgh,
        div_Hv, S, ∇p_rghf_deconstructed, ∇p_rghf_reconstructed,
        pressure_force_face, moments, rho1_val, rho2_val, mu1_val, rho1f, rho2f, ∇alpha,
        ∇alphaf, mixture, C_alpha, vof, sigma, kappaf, phirf, Hv, Uface, Hvface, rD,
        p_jump, body_jump, balanced, correction)
end
courant_criteria(s::Bound{<:VOFPISO}) = (ConvectiveCo(), InterfaceCo(s.model.flow.alpha, s.mdotf))

derived!(solver::Bound{<:Union{CompressibleFamily,VOFPISO}}) = update_effective_viscosity!(solver.model, solver.nueff, solver.mueff)

# the mass flux and effective viscosity are made after the first alpha step, from the mixture of the new alpha
function start!(solver::Bound{<:VOFPISO})
    (; model, config, mdotf, gradU, Uface, ∇alpha) = solver
    flux!(mdotf, Uface)
    grad!(∇alpha) # alphaf
    update_models!(solver, AfterPhase()) # the mixture of the start-up alpha, before the models that read it
    prime_face_nut!(model, config.boundaries, solver.region.clock.time, config)
    grad!(gradU) # for the stress term of the first time step
    nothing
end

function iterate!(solver::Bound{<:VOFPISO})
    (; model, config, mp_model, U, p, mdotf, rhoPhi, rDf, nueff, mueff, phi_gf, mules, gh,
        ghf, U_eqn, p_eqn, ∇p_rgh, div_Hv, ∇p_rghf_deconstructed, ∇p_rghf_reconstructed,
        pressure_force_face, moments, rho1_val, rho2_val, mu1_val, rho1f, rho2f, ∇alpha,
        ∇alphaf, mixture, C_alpha, vof, sigma, kappaf, phirf, Hv, Hvface, rD, gradU, p_jump, body_jump, balanced, correction) = solver
    (; alpha0, sources, div_alpha, div_mdotf, alpha_fluxf,
       alphaf_upwind, alphaf_HO, phiLf, phiAf,
       Pplus, Pminus, alpha_star, Rplus, Rminus,
       alphaMaxLocal, alphaMinLocal) = mules
    (; nuf, rho, rhof) = model.material
    (; alpha, alphaf, p_rgh) = model.flow
    (; boundaries) = config
    (; pref, inner_loops) = solver.params
    phases = values(params(model.material).phases)
    main, secondary = 1, 2
    clock = solver.region.clock
    time, dt = clock.time, clock.dt
    mesh = model.domain

    update_models!(solver, BeforeFlow())

    grad!(∇alpha)
    if mp_model isa DriftFlux
        (; U_prev, ∇U, DUmDt, Ur, Urf, ∇Ur, Urdotf, g_vec, diameter, tau_d_field, Sc_t) = mixture
        @. U_prev.x.values = U.x.values
        @. U_prev.y.values = U.y.values
        @. U_prev.z.values = U.z.values
        grad!(∇U)
        material_derivative!(DUmDt, U, U_prev, ∇U, dt)
        compute_Ur!(Ur, alpha, rho, g_vec, DUmDt,
                    ConstantScalar(phases[main].rho), ConstantScalar(phases[secondary].rho), ConstantScalar(dynamic_viscosity(phases[main])),
                    diameter, tau_d_field)
        turbulent_dispersion!(Ur, alpha, ∇alpha, model.turbulence, Sc_t)
        drift_face_velocity!(mesh, Urf, Ur, ∇Ur, mdotf, boundaries.U)
        flux!(mesh, Urdotf, Urf)
    end

    # Bounded alpha eqn. transport via MULES
    coefficients!(sources, clock)
    advance_alpha!(model, mp_model, ∇alpha, ∇alphaf, mdotf,
                   alpha0, alphaf_upwind, alphaf_HO, phirf, mixture, phiLf, phiAf,
                   alpha_fluxf, div_alpha, div_mdotf, sources,
                   Pplus, Pminus, alpha_star, Rplus, Rminus,
                   alphaMaxLocal, alphaMinLocal, C_alpha, dt, time, boundaries.alpha)

    update_models!(solver, AfterPhase()) # the material's mixture of the new alpha first
    derived!(solver)
    mass_flux!(mp_model, rhoPhi, alpha_fluxf, mdotf, rhof, rho1_val, rho2_val)

    # Interface curvature for surface tension (VOF only)
    mp_model isa VOF && update_curvature!(model, ∇alpha, ∇alphaf, vof.nhatf_prep, vof.kappa,
        kappaf, vof.grad_alpha_mag, boundaries.alpha)

    # Drift flux divergence (DriftFlux only)
    mp_model isa DriftFlux &&
        div_slip_outer!(mesh, mixture.div_slip_momentum, alphaf, rhof, rho1f, rho2f, mixture.Urf)

    isnothing(p_eqn.correction) || grad!(p_eqn.grad) # Ψ of this step's ρ, α and κ
    face_term!(mesh, pressure_force_face, jump_flux, boundaries.p_rgh, balanced) # A_f ∂J/∂n of Δp_rgh + gh_f Δρ + σκ_f Δα
    reconstruct!(mesh, ∇p_rgh.result, pressure_force_face, moments)

    solve!(U_eqn, -∇p_rgh)

    face_coefficient!(rDf, rD, U_eqn, boundaries.U)

    for i ∈ 1:inner_loops
        H!(Hv, U_eqn)
        flux!(mdotf, Hvface)
        ddt_correction!(mdotf, rD, rDf, U_eqn)
        face_term!(mesh, phi_gf, jump_flux, boundaries.p_rgh, body_jump) # body-force flux -rD_f A_f ∂J/∂n
        @. phi_gf = -phi_gf*rDf
        @. mdotf.values += phi_gf.values
        div!(div_Hv)

        solve!(p_eqn; reference=pref)

        correct_mass_flux!(mdotf, p_eqn, boundaries.U)
        face_term!(mesh, ∇p_rghf_deconstructed, jump_flux, boundaries.p_rgh, p_jump) # Rhie-Chow face pressure gradient
        @. ∇p_rghf_deconstructed = (phi_gf - (∇p_rghf_deconstructed*rDf + correction))/(rDf + eps(eltype(rDf.values)))
        reconstruct!(mesh, ∇p_rghf_reconstructed, ∇p_rghf_deconstructed, moments)
        @. U = Hv + rD*∇p_rghf_reconstructed
    end
    grad!(gradU) # read by the models and the next momentum solve; its face values are momentum.Uf
    grad!(∇p_rgh) # p_rghf: face values of the step's p_rgh

    @. p.values = p_rgh.values + (rho.values * gh.values)

    last_pass(solver) || return nothing
    update_models!(solver, AfterFlow())
    derived!(solver)
end

# NEW SECTION: interface Courant number ½Σ|ṁf|/V in cells near the interface, held to maxAlphaCo

struct InterfaceCo{A,F} <: FluxCourant
    alpha::A
    mdotf::F
end
Adapt.@adapt_structure InterfaceCo

target_courant(::InterfaceCo, mode) = mode.maxAlphaCo
@inline face_flux(c::InterfaceCo, fID) = abs(c.mdotf[fID])
@inline cell_weight(c::InterfaceCo, cID) = nearInterface(c.alpha[cID])

@inline nearInterface(alpha) = ifelse((alpha > 0.01) & (alpha < 0.99), one(alpha), zero(alpha))

function advance_alpha!(model, mp_model, ∇alpha, ∇alphaf, mdotf,
                        alpha_prev, alphaf_upwind, alphaf_HO, phirf, mixture, phiLf, phiAf,
                        alpha_fluxf, div_alpha, div_mdotf, sources,
                        Pplus, Pminus, alpha_star, Rplus, Rminus,
                        alphaMaxLocal, alphaMinLocal, C_alpha, dt, time, BCs)
    (; alpha, alphaf) = model.flow
    mesh = model.domain

    alpha_compression_flux!(mesh, mp_model, phirf, ∇alphaf, ∇alpha, mdotf, C_alpha, BCs)

    interpolate!(mesh, alphaf_upwind, alpha, Upwind(), mdotf, BCs, time)
    interpolate!(mesh, alphaf_HO, alpha, TVD(VanLeer()), mdotf, BCs, time; grad=∇alpha)

    @. phiLf.values = mdotf.values * alphaf_upwind.values

    antidiffusive_alpha_flux!(mesh, mp_model, phiAf, phiLf, mdotf, alphaf_HO, phirf, alpha, mixture, BCs, time)

    zero_boundary_faces!(phiAf, BCs)

    div!(Div(mdotf; mesh=model.domain, result=div_mdotf))
    mules_limit!(mp_model,
                 phiAf, alpha_prev, phiLf, div_mdotf, sources,
                 Pplus, Pminus, alpha_star, Rplus, Rminus,
                 alphaMaxLocal, alphaMinLocal,
                 dt, mesh, BCs)

    @. alpha_fluxf.values = phiLf.values + phiAf.values
    div!(Div(alpha_fluxf; mesh=model.domain, result=div_alpha))
    explicit_solve!(alpha, alpha_prev, div_alpha, div_mdotf, sources, dt)

    interpolate!(mesh, alphaf, alpha, TVD(VanLeer()), mdotf, BCs, time; grad=∇alpha)
    return nothing
end

# α = α⁰ - Δt(∇·(αϕ) - α⁰∇·ϕ) with the sources Su + Sp α, Sp implicit: α⁰∇·ϕ keeps a uniform α uniform where ∇·ϕ ≠ 0
function explicit_solve!(α, α⁰, divαϕ, divϕ, sources, dt)
    @. α.values = α⁰.values - dt*(divαϕ.values - α⁰.values*divϕ.values)
    implicit_sources!(α, sources, dt)
end

# α = (α + Δt Su)/(1 - Δt Sp)
implicit_sources!(α, ::Nothing, dt) = nothing
implicit_sources!(α, s, dt) = (@. α.values = (α.values + dt*s.Su.values)/(1 - dt*s.Sp.values); nothing)

# drift face velocity: van Leer, none through a boundary face but a connection (gradient from the connection's value)
function drift_face_velocity!(mesh, Urf, Ur, ∇Ur, mdotf, BCs)
    interpolate!(mesh, Urf, Ur, Linear(), nothing, BCs)
    grad!(∇Ur)
    interpolate!(mesh, Urf, Ur, TVD(VanLeer()), mdotf, BCs; grad=∇Ur)
    zero_boundary_faces!(Urf, BCs)
end

function alpha_compression_flux!(mesh, ::VOF, phirf, ∇alphaf, ∇alpha, mdotf, C_alpha, BCs)
    interpolate!(mesh, ∇alphaf, ∇alpha.result, Linear(), nothing, BCs)
    compression_flux!(mesh, phirf, ∇alphaf, mdotf, C_alpha, BCs)
end
alpha_compression_flux!(mesh, ::DriftFlux, phirf, ∇alphaf, ∇alpha, mdotf, C_alpha, BCs) = nothing

# high-order alpha flux less the low-order one
antidiffusive_alpha_flux!(mesh, ::VOF, phiAf, phiLf, mdotf, alphaf_HO, phirf, alpha, mixture, BCs, time) =
    @. phiAf.values = mdotf.values * alphaf_HO.values +
                        phirf.values * alphaf_HO.values * (1.0 - alphaf_HO.values) - phiLf.values

# drift flux of the dispersed phase 1 - α with α upwind by the drift flux's own sign, as OpenFOAM's driftFlux
function antidiffusive_alpha_flux!(mesh, ::DriftFlux, phiAf, phiLf, mdotf, alphaf_HO, phirf, alpha, mixture, BCs, time)
    (; Urdotf, alphaf_drift) = mixture
    interpolate!(mesh, alphaf_drift, alpha, Upwind(), Urdotf, BCs, time)
    @. phiAf.values = mdotf.values * alphaf_HO.values -
                        Urdotf.values * alphaf_drift.values * (1.0 - alphaf_drift.values) - phiLf.values
end


# the mass flux ρϕ: of the face mixture, or of the phase fluxes αϕ and (1 - α)ϕ of VOF's MULES step
mass_flux!(::DriftFlux, rhoPhi, alpha_fluxf, mdotf, rhof, ρ1, ρ2) = @. rhoPhi = mdotf*rhof
mass_flux!(::VOF, rhoPhi, alpha_fluxf, mdotf, rhof, ρ1, ρ2) = @. rhoPhi = alpha_fluxf*(ρ1 - ρ2) + mdotf*ρ2


function update_curvature!(model, ∇alpha, ∇alphaf, nhatf_prep, kappa, kappaf, grad_alpha_mag, BCs)
    mesh = model.domain
    grad!(∇alpha)
    interpolate!(mesh, ∇alphaf, ∇alpha.result, Linear(), nothing, BCs)
    nhat_prep!(mesh, nhatf_prep, ∇alphaf, BCs)
    div!(Div(nhatf_prep; mesh, result=kappa))
    G = ∇alpha.result
    foreach_cell(i -> grad_alpha_mag[i] = norm(G[i]), grad_alpha_mag)
    interpolate_weighted!(mesh, kappaf, kappa, grad_alpha_mag, BCs)
    return nothing
end

# the hydrostatic head g⋅x at the points x (cell or face centres)
head!(gh, g, x) = foreach_cell(i -> gh[i] = g⋅x[i], gh)

# NEW SECTION: MULES

# Zalesak limiter of the anti-diffusive face flux phiAf (high-order less low-order flux) so that the explicit update
# α = α⁰ - Δt/V Σ_f (phiL + phiA)_f stays within the bounds of mules_set_bounds!: the low-order predictor α* takes
# the low-order flux of every face, boundary faces included; P⁺ and P⁻ are the anti-diffusive fluxes into and out of
# a cell, R⁺ and R⁻ the fractions of them its room to the bounds allows. A connection (periodic pair) is limited as an
# interior face, with the cell across the seam; other boundary faces carry no anti-diffusive flux.
function mules_limit!(mp_model::AbstractMultiphase, phiAf, alpha_prev, phiLf, divϕ, sources, Pplus, Pminus,
        alpha_star, Rplus, Rminus, alphaMaxLocal, alphaMinLocal, dt, mesh, BCs)
    mules_set_bounds!(mp_model, alphaMaxLocal, alphaMinLocal, alpha_prev, mesh, BCs)
    surface_sum!((alpha_star, Pplus, Pminus), mesh) do f, s, i, j
        a = s*phiAf[f]
        (s*phiLf[f], max(-a, zero(a)), max(a, zero(a)))
    end
    V = mesh.cell_volume
    foreach_cell(i -> alpha_star[i] = alpha_prev[i] - dt/V[i]*alpha_star[i], alpha_star)
    @. alpha_star.values += dt*alpha_prev.values*divϕ.values
    implicit_sources!(alpha_star, sources, dt)
    Sp = _implicit_part(sources)
    foreach_cell(alpha_star) do i
        Rplus[i] = _fraction(_room(max(zero(dt), alphaMaxLocal[i] - alpha_star[i])*V[i]/dt, Sp, i, dt), Pplus[i])
        Rminus[i] = _fraction(_room(max(zero(dt), alpha_star[i] - alphaMinLocal[i])*V[i]/dt, Sp, i, dt), Pminus[i])
    end
    face_term!(mesh, phiAf, _mules_limited, BCs, phiAf, Rplus, Rminus)
end

# a drift-flux mixture: [0, 1], so a uniform α does not freeze the anti-diffusive drift flux
mules_set_bounds!(::DriftFlux, alphaMax, alphaMin, alpha, mesh, BCs) = (fill!(alphaMax.values, 1); fill!(alphaMin.values, 0))

# VOF: the extrema of α over each cell and its neighbours, within [0, 1], so no isolated α = 1 cell appears
function mules_set_bounds!(::VOF, alphaMax, alphaMin, alpha, mesh, BCs)
    @. alphaMax.values = alpha.values
    @. alphaMin.values = alpha.values
    surface_sum!((f, s, i, j) -> (alpha[j], alpha[j]), (alphaMax, alphaMin), mesh; op=(max, min), init=identity)
    @. alphaMax.values = min(1, alphaMax.values)
    @. alphaMin.values = max(0, alphaMin.values)
    connection_loop!(_mules_widen_bounds!, mesh, BCs, alpha, alphaMax, alphaMin)
end

# a connection widens the bounds of each of its cells with the cell across
@inline function _mules_widen_bounds!(fID, pfID, cID, pcID, transform, faces, cells, alpha_prev, alphaMaxLocal, alphaMinLocal)
    _widen_bounds!(alphaMaxLocal, alphaMinLocal, cID, alpha_prev[pcID])
    _widen_bounds!(alphaMaxLocal, alphaMinLocal, pcID, alpha_prev[cID])
end

@inline function _widen_bounds!(alphaMaxLocal, alphaMinLocal, cID, a)
    atomic_max!(alphaMaxLocal.values, cID, min(one(a), a))
    atomic_min!(alphaMinLocal.values, cID, max(zero(a), a))
end

_implicit_part(::Nothing) = nothing
_implicit_part(s) = s.Sp
# an implicit Sp scales the room α* leaves to its bounds by 1 - Δt Sp
@inline _room(q, ::Nothing, i, dt) = q
@inline _room(q, Sp, i, dt) = q*(1 - dt*Sp[i])
# the fraction of the flux P the room Q allows
@inline _fraction(Q, P) = P > eps(P) ? clamp(Q/P, zero(P), one(P)) : one(P)

# boundary faces (c1 = c2) unlimited: only connections carry anti-diffusive flux there
@inline function _mules_limited(fID, c1, c2, delta, faces, phiAf, Rplus, Rminus)
    fA = phiAf[fID]
    c1 == c2 && return fA
    fA * (fA > 0 ? min(Rplus[c2], Rminus[c1]) : min(Rplus[c1], Rminus[c2]))
end


"""
    compression_flux!(mesh, phirf, ∇alphaf, mdotf, C_alpha, BCs)

Anti-diffusive compression face flux:

    phir_f · Sf = min(Cα · |phi_f|/|Sf|, Phi_max) · (nnhatf · Sf)
"""
function compression_flux!(mesh, phirf, ∇alphaf, mdotf, C_alpha, BCs)
    area = mesh.faces.area
    TF = value_type(area)
    # Phi max limits the compression flux for numerical stability; a lazy reduction, nothing allocated
    phimax = maximum(Broadcast.instantiate(Broadcast.broadcasted(_phi_over_S, mdotf.values, area)))
    face_term!(mesh, phirf, _compression_flux, BCs, ∇alphaf, mdotf, TF(C_alpha), TF(phimax))
end

@inline _phi_over_S(phi, area) = abs(phi) / (area + eps(typeof(phi)))

@inline function _compression_flux(fID, c1, c2, delta, faces, ∇alphaf, mdotf, C_alpha, phimax)
    area, normal = faces.area[fID], faces.normal[fID]
    TF = typeof(area)
    grad_alpha     = ∇alphaf[fID]
    grad_alpha_mag = norm(grad_alpha)
    nhat = grad_alpha_mag > TF(1.0e-8) / delta ? grad_alpha / grad_alpha_mag : zero(grad_alpha)
    compr_speed = min(C_alpha * _phi_over_S(mdotf[fID], area), phimax)
    compr_speed * (nhat ⋅ (area * normal))
end

"""
    interpolate_weighted!(mesh, phif, phi, weight_field, BCs)

Weighted face interpolation: `phif[f] = (phi_c1·w_c1 + phi_c2·w_c2) /
(w_c1 + w_c2)`. With `w = |∇alpha|` it preserves kappa_f at interfaces and zeros
it in bulk where kappa is noisy.
"""
function interpolate_weighted!(mesh, phif::FaceScalarField, phi::ScalarField, weight_field::ScalarField, BCs)
    face_term!(mesh, phif, _weighted_value, BCs, phi, weight_field; partner=identity)
end

@inline function _weighted_value(fID, c1, c2, delta, faces, phi, w)
    w1 = w.values[c1]
    w2 = w.values[c2]
    denom = w1 + w2 + eps(eltype(w.values))
    (phi.values[c1] * w1 + phi.values[c2] * w2) / denom
end

"""
    nhat_prep!(mesh, nhatf_prep, ∇alphaf, BCs)

Builds a face-normal unit vector field from the face-interpolated alpha grad.
"""
nhat_prep!(mesh, nhatf_prep, ∇alphaf, BCs) = face_term!(mesh, nhatf_prep, _nhat, BCs, ∇alphaf; partner=identity)

# zero on a boundary face (one cell), as on a face of negligible alpha gradient
@inline function _nhat(fID, c1, c2, delta, faces, ∇alphaf)
    grad_alpha     = ∇alphaf[fID]
    grad_alpha_mag = norm(grad_alpha)
    noise_floor = 1e-8 / delta
    if c1 == c2 || grad_alpha_mag < noise_floor
        SVector(0.0, 0.0, 0.0)
    else
        grad_alpha / grad_alpha_mag
    end
end

# NEW SECTION: drift flux

# the material derivative DU/Dt = ∂U/∂t + (∇U)U, ∂U/∂t from the velocity of the step before
function material_derivative!(DUDt, U, U⁰, ∇U, dt)
    G = ∇U.result
    foreach_cell(i -> DUDt[i] = (U[i] - U⁰[i])/dt + G[i]*U[i], DUDt)
end

# the drift velocity of the dispersed phase: Schiller-Naumann drag against the buoyancy of the relative acceleration
# g - DU/Dt, per unit fraction of the continuous phase
function compute_Ur!(Ur, alpha, rho, g, DUmDt, rho1, rho2, mu1, d, tau_d)
    foreach_cell(Ur) do i
        Ur[i] = _drift_velocity(Ur[i], alpha[i], rho[i], rho1[i], rho2[i], mu1[i], tau_d[i], d, g - DUmDt[i])
    end
end

@inline function _drift_velocity(Ur, α, ρ, ρc, ρd, μc, τ, d, a)
    TF = typeof(ρ)
    Re = ρc*norm(Ur)*d/(μc + eps(TF))
    f = max(ifelse(Re < TF(1000), one(TF) + TF(0.15)*Re^TF(0.687), TF(0.0183)*Re), one(TF))
    (τ/(f + eps(TF)))*((ρd - ρ)/(ρd + eps(TF)))*a/max(α, TF(1e-3))
end

# turbulent dispersion: the drift of the gradient diffusion ν_t/Sc_t ∇α, per α(1 - α)
function turbulent_dispersion!(Ur, alpha, ∇alpha, turbulence, Sc_t)
    G, nut = ∇alpha.result, turbulence.nut
    foreach_cell(Ur) do i
        TF = eltype(G[i])
        Ur[i] = Ur[i] + (nut[i]/TF(Sc_t))/(max(alpha[i], TF(1e-3))*max(1 - alpha[i], TF(1e-3)) + eps(TF))*G[i]
    end
end
turbulent_dispersion!(Ur, alpha, ∇alpha, ::Union{Nothing,Declared{<:Laminar}}, Sc_t) = nothing

# ∇⋅(c (U_r⋅S) U_r)/V per cell, c = α(1 - α)(ρ₁ + ρ₂)/ρ on the faces: the drift stress of the mixture momentum
function div_slip_outer!(mesh, vector::VectorField, alphaf, rhof, rho1f, rho2f, Urf)
    A, n, V = mesh.faces.area, mesh.faces.normal, mesh.cell_volume
    surface_sum!(vector, mesh) do f, s, i, j
        u, α = Urf[f], alphaf[f]
        c = α*(1 - α)*(rho1f[f] + rho2f[f])/(rhof[f] + eps(α))
        (c*(u⋅n[f])*A[f]*s)*u
    end
    foreach_cell(i -> vector[i] = vector[i]/V[i], vector)
end

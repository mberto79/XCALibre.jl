export VOFPISO

"""
    VOFPISO(; ncorrectors=0, pref=nothing, inner_loops=3, cAlpha=1.0, flux_memory=nothing)

Transient two-phase flow (`VOF` or `DriftFlux`): the volume fraction by MULES, then a PISO step for `U` and `p_rgh`.
`ncorrectors`, `pref`, `inner_loops`, `flux_memory`: as in [`PISO`](@ref); `cAlpha`: interface compression of a VOF flow.
"""
@kwdef struct VOFPISO{P,T,Y<:Union{Nothing,FluxMemory}} <: AbstractAlgorithm
    pref::P = nothing
    inner_loops::Int = 3
    ncorrectors::Int = 0
    cAlpha::T = 1.0
    flux_memory::Y = nothing
end

built_on(::Type{<:VOFPISO}) = :flow
accepts(::Type{<:VOFPISO}, flow) = flow isa AbstractMultiphase
slots(::Type{<:VOFPISO}) = (BeforeFlow(), AfterPhase(), AfterMomentum(), AfterFlow())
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
    (; solvers, schemes, boundaries) = config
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

    # MULES starts from old(alpha) on every pass
    mules = (transport=MULES(alpha; region=state.region, bounds=mules_bounds(mp_model, TF),
            sources=field_sources(state.region, :alpha, alpha)),
        alphaf_upwind=FaceScalarField(mesh), alphaf_HO=FaceScalarField(mesh), phiLf=FaceScalarField(mesh),
        phiAf=FaceScalarField(mesh))
    share!(state.region, :alpha_flux, mules.transport.flux) # read by the energy model

    (; gh, ghf) = model.flow
    g = mp_model.gravity
    on_geometry!(state.region, () -> (head!(gh, g, mesh.cell_centre); head!(ghf, g, mesh.faces.centre)))


    U_terms = Time(rho, U) + Divergence(rhoPhi, U) -
        viscous_stress(state, mueff, U, cell_mueff(rho, nu, model.turbulence))
    U_eqn = Equation(mp_model isa DriftFlux ? U_terms == -Source(extra_models[1]) : U_terms == 0;
        name=:U, region=state.region, bcs=boundaries.U, schemes=schemes.U, solver=solvers.U,
        bindings)

    sigma = mp_model isa VOF ? params(model.material).sigma : zero(TF)
    kappaf = mp_model isa VOF ? FaceScalarField(mesh) : ConstantScalar(zero(TF))
    # the face jump p_rgh balances: Δp_rgh + gh_f Δρ + σκ_f Δα (κ = ∇⋅n̂, n̂ along ∇α); at rest it is zero on every face.
    # Across a connection it is p, not p_rgh, that is periodic: gh of the cell across is off by g⋅shift
    # ρ = ρ₁α + ρ₂(1 - α): Δρ from α, whose face values interpolate as those of p_rgh
    p_jump = FaceJump(∇p_rgh)
    Δρ = phases[main].rho - phases[secondary].rho
    surface = interface_pressure(mp_model, state.region, alpha)
    body_jump = with_interface_pressure(Δρ*(ghf*FaceJump(alpha, alphaf)) + sigma*(kappaf*FaceJump(alpha, alphaf)) + ShiftJump(rho, g),
        surface, FaceJump(alpha, alphaf))
    Ψ = Grad(p_jump + body_jump; region=state.region, scheme=LeastSquares(), bcs=boundaries.p_rgh)

    # p_rgh takes the pressure schemes; it is not under-relaxed
    p_eqn = Equation(-Laplacian(rDf, p_rgh) == -Source(divHv);
        name=:p_rgh, region=state.region, bcs=boundaries.p_rgh, schemes=schemes.p, solver=solvers.p_rgh,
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

    rho_sum = TF(rho1_val) + TF(rho2_val) # ρ₁ + ρ₂ of the drift stress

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
        nhatf = FaceVectorField(mesh)
        (; nhatf, kappa=Div(nhatf; mesh), grad_alpha_mag=ScalarField(mesh))
    else
        nothing
    end
    phirf  = FaceScalarField(mesh)
    Hv     = VectorField(mesh)
    Uface  = FaceView(U; region=state.region, bcs=boundaries.U, buffer=model.flow.Uf)
    Hvface = FaceView(Hv; region=state.region, bcs=boundaries.U, buffer=face_work(state.region, Hv))
    rD     = ScalarField(mesh)

    (; model, config, mp_model, U, p, mdotf, rhoPhi, rDf, nueff, mueff,
        divHv, phi_gf, mules, gh, ghf, gradU, U_eqn, p_eqn, ∇p_rgh,
        div_Hv, S, ∇p_rghf_deconstructed, ∇p_rghf_reconstructed,
        pressure_force_face, moments, rho1_val, rho2_val, mu1_val, rho_sum, ∇alpha,
        ∇alphaf, mixture, C_alpha, vof, sigma, kappaf, phirf, Hv, Uface, Hvface, rD,
        p_jump, body_jump, balanced, correction, surface)
end
courant_criteria(s::Bound{<:VOFPISO}) = (ConvectiveCo(), InterfaceCo(s.model.flow.alpha, s.mdotf))

derived!(solver::Bound{<:Union{CompressibleFamily,VOFPISO}}) = update_effective_viscosity!(solver.model, solver.nueff, solver.mueff)

# the mass flux and effective viscosity are made after the first alpha step, from the mixture of the new alpha
function start!(solver::Bound{<:VOFPISO})
    (; model, config, mdotf, gradU, Uface, ∇alpha) = solver
    flux!(mdotf, Uface)
    grad!(∇alpha) # alphaf
    update_models!(solver, AfterPhase()) # the mixture of the start-up alpha, before the models that read it
    prime_face_nut!(model, config.boundaries, solver.region.clock.time)
    foreach(ModelPhysics.diffusivity!, solver.models)
    grad!(gradU) # for the stress term of the first time step
    nothing
end

function iterate!(solver::Bound{<:VOFPISO})
    (; model, config, mp_model, U, p, mdotf, rhoPhi, rDf, nueff, mueff, phi_gf, mules, gh,
        ghf, U_eqn, p_eqn, ∇p_rgh, div_Hv, ∇p_rghf_deconstructed, ∇p_rghf_reconstructed,
        pressure_force_face, moments, rho1_val, rho2_val, mu1_val, rho_sum, ∇alpha,
        ∇alphaf, mixture, C_alpha, vof, sigma, kappaf, phirf, Hv, Hvface, rD, gradU, p_jump, body_jump, balanced, correction, surface) = solver
    (; sources, flux) = mules.transport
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
        drift_velocity!(Ur, alpha, rho, g_vec, DUmDt,
                    ConstantScalar(phases[main].rho), ConstantScalar(phases[secondary].rho), ConstantScalar(dynamic_viscosity(phases[main])),
                    diameter, tau_d_field)
        turbulent_dispersion!(Ur, alpha, ∇alpha, model.turbulence, Sc_t)
        drift_face_velocity!(mesh, Urf, Ur, ∇Ur, mdotf)
        flux!(mesh, Urdotf, Urf)
    end

    # Bounded alpha eqn. transport via MULES
    coefficients!(sources, clock)
    advance_alpha!(model, mp_model, ∇alpha, ∇alphaf, mdotf, mules, phirf, mixture, C_alpha, time, boundaries.alpha)

    update_models!(solver, AfterPhase()) # the material's mixture of the new alpha first
    derived!(solver)
    mass_flux!(mp_model, rhoPhi, flux, mdotf, rhof, rho1_val, rho2_val)

    # Interface curvature for surface tension (VOF only)
    mp_model isa VOF && update_curvature!(model, ∇alpha, ∇alphaf, vof.nhatf, vof.kappa,
        kappaf, vof.grad_alpha_mag)
    interface_pressure!(surface, vof, clock, mesh)

    # Drift flux divergence (DriftFlux only)
    mp_model isa DriftFlux &&
        drift_stress_divergence!(mesh, mixture.div_slip_momentum, alphaf, rhof, rho_sum, mixture.Urf)

    isnothing(p_eqn.correction) || grad!(p_eqn.grad) # Ψ of this step's ρ, α and κ
    face_term!(mesh, pressure_force_face, jump_flux, balanced) # A_f ∂J/∂n of Δp_rgh + gh_f Δρ + σκ_f Δα
    reconstruct!(mesh, ∇p_rgh.result, pressure_force_face, moments)

    solve!(U_eqn, -∇p_rgh)
    update_models!(solver, AfterMomentum()) # with the fluxes of the α step, before the pressure changes ϕ

    face_coefficient!(rDf, rD, U_eqn, boundaries.U)

    for i ∈ 1:inner_loops
        H!(Hv, U_eqn)
        flux!(mdotf, Hvface)
        ddt_correction!(mdotf, rD, rDf, U_eqn)
        face_term!(mesh, phi_gf, jump_flux, body_jump) # body-force flux -rD_f A_f ∂J/∂n
        @. phi_gf = -phi_gf*rDf
        @. mdotf.values += phi_gf.values
        div!(div_Hv)

        solve!(p_eqn; reference=pref)

        correct_mass_flux!(mdotf, p_eqn, boundaries.U)
        face_term!(mesh, ∇p_rghf_deconstructed, jump_flux, p_jump) # Rhie-Chow face pressure gradient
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

# NEW SECTION: interface Courant number ½Σ|ṁf|/V in cells near the interface, held to max_alpha_courant

struct InterfaceCo{A,F} <: FluxCourant
    alpha::A
    mdotf::F
end
Adapt.@adapt_structure InterfaceCo

target_courant(::InterfaceCo, mode) = mode.max_alpha_courant
@inline face_flux(c::InterfaceCo, fID) = abs(c.mdotf[fID])
@inline cell_weight(c::InterfaceCo, cID) = nearInterface(c.alpha[cID])

@inline nearInterface(alpha) = ifelse((alpha > 0.01) & (alpha < 0.99), one(alpha), zero(alpha))

function advance_alpha!(model, mp_model, ∇alpha, ∇alphaf, mdotf, mules, phirf, mixture, C_alpha, time, BCs)
    (; alpha, alphaf) = model.flow
    (; transport, alphaf_upwind, alphaf_HO, phiLf, phiAf) = mules
    mesh = model.domain

    alpha_compression_flux!(mesh, mp_model, phirf, ∇alphaf, ∇alpha, mdotf, C_alpha)

    # upwind of the old level on every pass: bounded while the inflow Courant number is below 1
    interpolate!(mesh, alphaf_upwind, transport.old, Upwind(), mdotf, BCs, time)
    interpolate!(mesh, alphaf_HO, alpha, TVD(VanLeer()), mdotf, BCs, time; grad=∇alpha)

    @. phiLf.values = mdotf.values * alphaf_upwind.values

    antidiffusive_alpha_flux!(mesh, mp_model, phiAf, phiLf, mdotf, alphaf_HO, phirf, alpha, mixture, BCs, time)
    mules!(transport, mdotf, phiLf, phiAf)

    interpolate!(mesh, alphaf, alpha, TVD(VanLeer()), mdotf, BCs, time; grad=∇alpha)
    return nothing
end

# VOF: local extrema, so no isolated α = 1 cell appears; drift flux: [0, 1], so a uniform α keeps its drift flux
mules_bounds(::VOF, TF) = LocalExtrema(zero(TF), one(TF))
mules_bounds(::DriftFlux, TF) = (zero(TF), one(TF))

# drift face velocity: van Leer, none through a boundary face but a connection (gradient from the connection's value)
function drift_face_velocity!(mesh, Urf, Ur, ∇Ur, mdotf)
    interpolate!(mesh, Urf, Ur)
    grad!(∇Ur)
    interpolate!(mesh, Urf, Ur, TVD(VanLeer()), mdotf; grad=∇Ur)
    zero_boundary_faces!(Urf, mesh)
end

function alpha_compression_flux!(mesh, ::VOF, phirf, ∇alphaf, ∇alpha, mdotf, C_alpha)
    interpolate!(mesh, ∇alphaf, ∇alpha.result)
    compression_flux!(mesh, phirf, ∇alphaf, mdotf, C_alpha)
end
alpha_compression_flux!(mesh, ::DriftFlux, phirf, ∇alphaf, ∇alpha, mdotf, C_alpha) = nothing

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


function update_curvature!(model, ∇alpha, ∇alphaf, nhatf, kappa, kappaf, grad_alpha_mag)
    mesh = model.domain
    grad!(∇alpha)
    interpolate!(mesh, ∇alphaf, ∇alpha.result)
    interface_normal!(mesh, nhatf, ∇alphaf)
    div!(kappa)
    G = ∇alpha.result
    foreach_cell(i -> grad_alpha_mag[i] = norm(G[i]), grad_alpha_mag)
    interpolate_weighted!(mesh, kappaf, kappa, grad_alpha_mag)
    return nothing
end

# the sources `interface_pressure` (Pa) of a VOF flow, a pressure p_s on the first phase at its surface: the force p_s ∇α,
# balanced on the faces by the pressure as σκ∇α is (a cell force would drive the light phase)
interface_pressure(flow, region, alpha) = nothing
function interface_pressure(::VOF, region, alpha)
    sources = field_sources(region, :interface_pressure, alpha)
    isnothing(sources) ? nothing : (; sources, face=FaceScalarField(region_mesh(region)))
end
with_interface_pressure(jump, ::Nothing, Δα) = jump
with_interface_pressure(jump, surface, Δα) = jump + (-1)*(surface.face*Δα)
interface_pressure!(::Nothing, vof, clock, mesh) = nothing
function interface_pressure!(surface, vof, clock, mesh)
    coefficients!(surface.sources, clock)
    exchange!(mesh, surface.sources.Su)
    interpolate_weighted!(mesh, surface.face, surface.sources.Su, vof.grad_alpha_mag)
end

# the hydrostatic head g⋅x at the points x (cell or face centres)
head!(gh, g, x) = (gh.values .= dot.(Ref(g), x); gh)

"""
    compression_flux!(mesh, phirf, ∇alphaf, mdotf, C_alpha)

Anti-diffusive compression face flux:

    phir_f · Sf = min(Cα · |phi_f|/|Sf|, Phi_max) · (nnhatf · Sf)
"""
function compression_flux!(mesh, phirf, ∇alphaf, mdotf, C_alpha)
    area = mesh.faces.area
    TF = value_type(area)
    # Phi max limits the compression flux for numerical stability; a lazy reduction, nothing allocated
    phimax = global_max(maximum(Broadcast.instantiate(Broadcast.broadcasted(_phi_over_S, mdotf.values, area)); init=zero(TF)), mesh)
    face_term!(mesh, phirf, _compression_flux, ∇alphaf, mdotf, TF(C_alpha), TF(phimax))
end

@inline _phi_over_S(phi, area) = abs(phi) / (area + eps(typeof(phi)))

@inline function _compression_flux(face, ∇alphaf, mdotf, C_alpha, phimax)
    area, normal, f = face.area, face.normal, face.id
    compr_speed = min(C_alpha * _phi_over_S(mdotf[f], area), phimax)
    compr_speed * (interface_normal(∇alphaf[f], face.delta) ⋅ (area * normal))
end

# the interface unit normal ∇α/|∇α|, zero below a noise floor of 1e-8 per cell distance
@inline interface_normal(g, delta) = (m = norm(g); m > typeof(m)(1.0e-8) / delta ? g / m : zero(g))

"""
    interpolate_weighted!(mesh, phif, phi, weight_field)

Weighted face interpolation: `phif[f] = (phi_c1·w_c1 + phi_c2·w_c2) /
(w_c1 + w_c2)`. With `w = |∇alpha|` it preserves kappa_f at interfaces and zeros
it in bulk where kappa is noisy.
"""
function interpolate_weighted!(mesh, phif::FaceScalarField, phi, weight_field::ScalarField)
    face_term!(mesh, phif, _weighted_value, phi, weight_field; partner=identity)
end

@inline function _weighted_value(face, phi, w)
    c1, c2 = face.P, face.N
    w1, w2 = w[c1], w[c2]
    (phi[c1] * w1 + phi[c2] * w2) / (w1 + w2 + eps(typeof(w1)))
end

"""
    interface_normal!(mesh, nhatf_prep, ∇alphaf)

Builds a face-normal unit vector field from the face-interpolated alpha grad.
"""
interface_normal!(mesh, nhatf_prep, ∇alphaf) = face_term!(mesh, nhatf_prep, _nhat, ∇alphaf; partner=identity)

# zero on a boundary face (one cell), as on a face of negligible alpha gradient
@inline _nhat(face, ∇alphaf) = joins_cells(face) ? interface_normal(∇alphaf[face.id], face.delta) : zero(∇alphaf[face.id])

# NEW SECTION: drift flux

# the material derivative DU/Dt = ∂U/∂t + (∇U)U, ∂U/∂t from the velocity of the step before
function material_derivative!(DUDt, U, U⁰, ∇U, dt)
    G = ∇U.result
    foreach_cell(i -> DUDt[i] = (U[i] - U⁰[i])/dt + G[i]*U[i], DUDt)
end

# the drift velocity of the dispersed phase: Schiller-Naumann drag against the buoyancy of the relative acceleration
# g - DU/Dt, per unit fraction of the continuous phase
function drift_velocity!(Ur, alpha, rho, g, DUmDt, rho1, rho2, mu1, d, tau_d)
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
function drift_stress_divergence!(mesh, vector::VectorField, alphaf, rhof, rho_sum, Urf)
    A, n, V = mesh.faces.area, mesh.faces.normal, mesh.cell_volume
    surface_sum!(vector, mesh) do f, s, i, j
        u, α = Urf[f], alphaf[f]
        c = α*(1 - α)*rho_sum/(rhof[f] + eps(α))
        (c*(u⋅n[f])*A[f]*s)*u
    end
    foreach_cell(i -> vector[i] = vector[i]/V[i], vector)
end

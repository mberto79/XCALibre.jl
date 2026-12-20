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
writes(::Type{<:VOFPISO}) = (:rho, :rhof, :nu, :nuf) # the mixture properties (stage 9: TwoPhaseMixture)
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
    (; solvers, schemes, runtime, hardware, boundaries) = config
    (; backend) = hardware
    (; U, p) = model.flow
    (; alpha, alphaf, p_rgh, p_rghf) = model.flow
    (; rho, rhof, nu, nuf) = model.material
    mp_model = params(model.flow)
    phases = values(params(model.material).phases)
    main, secondary = 1, 2 # alpha is the fraction of the first phase
    mesh = model.domain
    TF = value_type(mesh)
    n_cells = length(mesh.cells)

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

    blend_properties!(rho, alpha, phases[main].rho, phases[secondary].rho)
    blend_properties!(rhof, alphaf, phases[main].rho, phases[secondary].rho)
    blend_properties!(nuf, alphaf, kinematic_viscosity(phases[main]), kinematic_viscosity(phases[secondary]))

    (; gh, ghf) = model.flow
    g = mp_model.gravity
    check_shift_perpendicular(boundaries.p_rgh, g, "gravity") # g·h of a parent face serves both faces of its pair
    on_geometry!(state.region, () -> (compute_gh!(mesh, gh, g); compute_ghf!(mesh, ghf, g)))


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
    moments = KernelAbstractions.allocate(backend, TF, n_cells, 9)

    rho1_val = phases[main].rho
    rho2_val = phases[secondary].rho
    mu1_val  = dynamic_viscosity(phases[main])
    mu2_val  = dynamic_viscosity(phases[secondary])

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
        pressure_force_face, moments, rho1_val, rho2_val, mu1_val, mu2_val, rho1f, rho2f, ∇alpha,
        ∇alphaf, mixture, C_alpha, vof, sigma, kappaf, phirf, Hv, Uface, Hvface, rD,
        p_jump, body_jump, balanced, correction)
end
courant_criteria(s::Bound{<:VOFPISO}) = (ConvectiveCo(), InterfaceCo(s.model.flow.alpha, s.mdotf))

derived!(solver::Bound{<:Union{CompressibleFamily,VOFPISO}}) = update_effective_viscosity!(solver.model, solver.nueff, solver.mueff)

function start!(solver::Bound{<:VOFPISO})
    (; model, config, mdotf, rhoPhi, gradU, Uface) = solver
    flux!(mdotf, Uface)
    rhof = model.material.rhof
    @. rhoPhi.values = mdotf.values * rhof.values
    prime_face_nut!(model, config.boundaries, solver.region.clock.time, config)
    derived!(solver)
    grad!(gradU) # for the stress term of the first time step
    nothing
end

function iterate!(solver::Bound{<:VOFPISO})
    (; model, config, mp_model, U, p, mdotf, rhoPhi, rDf, nueff, mueff, phi_gf, mules, gh,
        ghf, U_eqn, p_eqn, ∇p_rgh, div_Hv, ∇p_rghf_deconstructed, ∇p_rghf_reconstructed,
        pressure_force_face, moments, rho1_val, rho2_val, mu1_val, mu2_val, rho1f, rho2f, ∇alpha,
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
        compute_DUmDt!(DUmDt, U, U_prev, ∇U, dt)
        compute_Ur!(Ur, alpha, rho, g_vec, DUmDt,
                    ConstantScalar(phases[main].rho), ConstantScalar(phases[secondary].rho), ConstantScalar(dynamic_viscosity(phases[main])),
                    diameter, tau_d_field)
        turbulent_dispersion!(Ur, alpha, ∇alpha, model.turbulence, Sc_t, config)
        drift_face_velocity!(mesh, Urf, Ur, ∇Ur, mdotf, boundaries.U)
        face_dot_Sf!(mesh, Urdotf, Urf)
    end

    # Bounded alpha eqn. transport via MULES
    coefficients!(sources, clock)
    advance_alpha!(model, mp_model, ∇alpha, ∇alphaf, mdotf,
                   alpha0, alphaf_upwind, alphaf_HO, phirf, mixture, phiLf, phiAf,
                   alpha_fluxf, div_alpha, div_mdotf, sources,
                   Pplus, Pminus, alpha_star, Rplus, Rminus,
                   alphaMaxLocal, alphaMinLocal, C_alpha, dt, time, config)

    # mixture property update from the new alpha
    update_mixture_properties!(model, alpha_fluxf, mdotf, rhoPhi, nueff, mueff,
                               rho1_val, rho2_val, mu1_val, mu2_val, config)

    # Interface curvature for surface tension (VOF only)
    mp_model isa VOF && update_curvature!(model, ∇alpha, ∇alphaf, vof.nhatf_prep, vof.kappa,
        kappaf, vof.grad_alpha_mag, time, config)

    # Drift flux divergence (DriftFlux only)
    mp_model isa DriftFlux &&
        div_slip_outer!(mesh, mixture.div_slip_momentum, alphaf, rhof, rho1f, rho2f, mixture.Urf)
    update_models!(solver, AfterPhase())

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

        correct_mass_flux!(mdotf, p_eqn, config)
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
                        alphaMaxLocal, alphaMinLocal, C_alpha, dt, time, config)
    (; alpha, alphaf) = model.flow
    (; schemes, boundaries) = config
    mesh = model.domain

    alpha_compression_flux!(mesh, mp_model, phirf, ∇alphaf, ∇alpha, mdotf, C_alpha, boundaries.alpha)

    interpolate!(mesh, alphaf_upwind, alpha, Upwind(), mdotf, boundaries.alpha, time)
    interpolate!(mesh, alphaf_HO, alpha, TVD(VanLeer()), mdotf, boundaries.alpha, time; grad=∇alpha)

    @. phiLf.values = mdotf.values * alphaf_upwind.values

    antidiffusive_alpha_flux!(mesh, mp_model, phiAf, phiLf, mdotf, alphaf_HO, phirf, alpha, mixture, boundaries.alpha, time)

    zero_boundary_faces!(phiAf, boundaries.alpha)

    mules_limit!(mp_model,
                 phiAf, alpha_prev, phiLf, sources,
                 Pplus, Pminus, alpha_star, Rplus, Rminus,
                 alphaMaxLocal, alphaMinLocal,
                 dt, mesh, config)

    @. alpha_fluxf.values = phiLf.values + phiAf.values
    div!(Div(alpha_fluxf; mesh=model.domain, result=div_alpha))
    div!(Div(mdotf; mesh=model.domain, result=div_mdotf))
    explicit_solve!(alpha, alpha_prev, div_alpha, div_mdotf, sources, dt)

    interpolate!(mesh, alphaf, alpha, TVD(VanLeer()), mdotf, boundaries.alpha, time; grad=∇alpha)
    return nothing
end

# α = α⁰ - Δt(∇·(αϕ) - α⁰∇·ϕ); with sources (Su + Sp α) as OpenFOAM's MULES::explicitSolve, Sp implicit
explicit_solve!(α, α⁰, divαϕ, divϕ, ::Nothing, dt) = @. α.values = α⁰.values - dt*(divαϕ.values - α⁰.values*divϕ.values)
explicit_solve!(α, α⁰, divαϕ, divϕ, s, dt) =
    @. α.values = (α⁰.values + dt*(s.Su.values - divαϕ.values + α⁰.values*divϕ.values))/(1 - dt*s.Sp.values)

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


function update_mixture_properties!(model, alpha_fluxf, mdotf, rhoPhi, nueff, mueff,
                                    rho1_val, rho2_val, mu1_val, mu2_val, config)
    (; rho, rhof, nu, nuf) = model.material
    (; alpha, alphaf) = model.flow

    blend_mixture!(rho, nu, alpha, rho1_val, rho2_val, mu1_val, mu2_val)
    blend_mixture!(rhof, nuf, alphaf, rho1_val, rho2_val, mu1_val, mu2_val)

    update_effective_viscosity!(model, nueff, mueff)

    blend_rhoPhi!(params(model.flow), rhoPhi, alpha_fluxf, mdotf, rhof, rho1_val, rho2_val)
    return nothing
end

blend_rhoPhi!(::DriftFlux, rhoPhi, alpha_fluxf, mdotf, rhof, rho1_val, rho2_val) =
    @. rhoPhi.values = mdotf.values * rhof.values

blend_rhoPhi!(::VOF, rhoPhi, alpha_fluxf, mdotf, rhof, rho1_val, rho2_val) =
    @. rhoPhi.values = alpha_fluxf.values * (rho1_val - rho2_val) + mdotf.values * rho2_val



function update_curvature!(model, ∇alpha, ∇alphaf, nhatf_prep, kappa, kappaf,
                           grad_alpha_mag, time, config)
    (; alpha, alphaf) = model.flow
    (; boundaries) = config
    mesh = model.domain
    grad!(∇alpha)
    interpolate!(mesh, ∇alphaf, ∇alpha.result, Linear(), nothing, boundaries.alpha)
    nhat_prep!(mesh, nhatf_prep, ∇alphaf, boundaries.alpha)
    div!(Div(nhatf_prep; mesh, result=kappa))
    cell_grad_magnitude!(grad_alpha_mag, ∇alpha)
    interpolate_weighted!(mesh, kappaf, kappa, grad_alpha_mag, boundaries.alpha)
    return nothing
end


"""
    blend_properties!(property_field, alpha_field, property_0, property_1)

Linearly blends a per-phase scalar property using the volume-fraction field:

    property_field = property_0 * alpha + property_1 * (1 - alpha)
"""
function blend_properties!(property_field, alpha_field, property_0, property_1)
    @. property_field.values = (property_0 * alpha_field.values) + (property_1 * (1.0 - alpha_field.values))
    nothing
end

# mixture density ρ = ρ₀α + ρ₁(1 - α) and kinematic viscosity (μ₀α + μ₁(1 - α))/ρ in one pass
blend_mixture!(rho, nu, alpha, rho_0, rho_1, mu_0, mu_1) =
    launch!(_blend_mixture!, length(rho), rho, nu, alpha, rho_0, rho_1, mu_0, mu_1)

@kernel inbounds=true function _blend_mixture!(rho, nu, alpha, rho_0, rho_1, mu_0, mu_1)
    i = @index(Global)
    a = alpha[i]
    rho[i] = (rho_0 * a) + (rho_1 * (1.0 - a))
    nu[i] = (mu_0 * a + mu_1 * (1.0 - a)) / rho[i]
end


"""
    compute_gh!(mesh, gh, g)

Computes `g . x` at cell centres. Used for hydrostatic pressure reconstruction.
"""
function compute_gh!(mesh, gh, g)
    cells = mesh.cells
    launch!(_compute_gh!, length(gh), gh, g, cells)
end
@kernel inbounds=true function _compute_gh!(gh, g, cells)
    i = @index(Global)
    (; centre) = cells[i]
    gh[i] = (g ⋅ centre)
end


"""
    compute_ghf!(mesh, ghf, g)

Computes `g . x` at face centres.
"""
function compute_ghf!(mesh, ghf, g)
    faces = mesh.faces
    launch!(_compute_ghf!, length(ghf), ghf, g, faces)
end
@kernel inbounds=true function _compute_ghf!(ghf, g, faces)
    i = @index(Global)
    (; centre) = faces[i]
    ghf[i] = (g ⋅ centre)
end



"""
    reconstruct!(mesh, phi::VectorField, psif::FaceScalarField, moments)

Least-squares reconstruction of a cell-centred vector field `phi` from a
face-normal scalar field `psif`. Both internal and boundary faces contribute to
the least-squares system. `moments` is a preallocated `(ncells, 9)` scratch
array. Required for discretisation consistency.

"""
function reconstruct!(mesh, phi::VectorField, psif::FaceScalarField, moments)
    (; cells, cell_faces, faces) = mesh

    ndrange = length(cells)
    launch!(_reconstruct_internal_moments!, ndrange, cells, cell_faces, faces, psif, moments)

    n_boundary_cells = length(mesh.boundary_cells)
    if n_boundary_cells > 0
        # psif is 0 on boundary faces other than connections for the multiphase callers, which makes this the constraint n_b⋅u = 0; potential_flow! passes a real boundary flux
        launch!(_reconstruct_boundary_moments!, n_boundary_cells, faces, psif, moments,
            mesh.boundary_cells, mesh.boundary_cell_faces_range, mesh.boundary_cell_faces)
    end

    # the 3D branch inverts a moment matrix singular in 2D
    if _mesh_dim(mesh) == 2
        launch!(_reconstruct_operation_2D!, ndrange, phi, moments)
    else
        launch!(_reconstruct_operation_3D!, ndrange, phi, moments)
    end
end

@kernel function _reconstruct_internal_moments!(
    cells::AbstractArray{Cell{TF,SV,UR}}, cell_faces, faces, psif, moments
) where {TF,SV,UR}
    i = @index(Global)
    @inbounds begin
        (; faces_range) = cells[i]

        M = zero(SMatrix{3,3,TF})
        b = zero(SVector{3,TF})

        for fi ∈ faces_range
            fID = cell_faces[fi]
            (; area, normal) = faces[fID]
            M += area*(normal*normal')
            b += psif[fID]*normal
        end

        moments[i,1] = M[1,1]; moments[i,2] = M[1,2]; moments[i,3] = M[1,3]
        moments[i,4] = M[2,2]; moments[i,5] = M[2,3]; moments[i,6] = M[3,3]
        moments[i,7] = b[1];   moments[i,8] = b[2];   moments[i,9] = b[3]
    end
end

# one work item per boundary cell adds its faces in face order (deterministic)
@kernel function _reconstruct_boundary_moments!(faces, psif, moments, boundary_cells, boundary_cell_faces_range, boundary_cell_faces)
    j = @index(Global)
    @inbounds begin
        cID = boundary_cells[j]
        for k ∈ boundary_cell_faces_range[j]
            fID = boundary_cell_faces[k]
            area, normal = faces.area[fID], faces.normal[fID]
            M = area*(normal*normal')
            b = psif[fID]*normal

            moments[cID,1] += M[1,1]
            moments[cID,2] += M[1,2]
            moments[cID,3] += M[1,3]
            moments[cID,4] += M[2,2]
            moments[cID,5] += M[2,3]
            moments[cID,6] += M[3,3]
            moments[cID,7] += b[1]
            moments[cID,8] += b[2]
            moments[cID,9] += b[3]
        end
    end
end

@kernel function _reconstruct_operation_2D!(phi, moments)
    i = @index(Global)
    @inbounds begin
        TF = eltype(moments)
        m11 = moments[i,1]; m12 = moments[i,2]; m22 = moments[i,4]

        M = SMatrix{2,2,TF}(m11, m12, m12, m22)
        b = SVector(moments[i,7], moments[i,8])

        d = det(M)
        scale = max(abs(m11), abs(m22))
        u = abs(d) > eps(TF)*scale^2 ? M\b : zero(SVector{2,TF})

        phi[i] = SVector(u[1], u[2], zero(TF))
    end
end

@kernel function _reconstruct_operation_3D!(phi, moments)
    i = @index(Global)
    @inbounds begin
        TF = eltype(moments)
        m11 = moments[i,1]; m12 = moments[i,2]; m13 = moments[i,3]
        m22 = moments[i,4]; m23 = moments[i,5]; m33 = moments[i,6]

        M = SMatrix{3,3,TF}(m11, m12, m13, m12, m22, m23, m13, m23, m33)
        b = SVector(moments[i,7], moments[i,8], moments[i,9])

        d = det(M)
        scale = max(abs(m11), abs(m22), abs(m33))

        phi[i] = abs(d) > eps(TF)*scale^3 ? M\b : zero(SVector{3,TF})
    end
end


"""
    mules_limit!(mp_model::AbstractMultiphase,
                 phiAf, alpha_prev, phiLf,
                 Pplus, Pminus, alpha_star, Rplus, Rminus,
                 alphaMaxLocal, alphaMinLocal,
                 dt, mesh, config)

Unified MULES (Zalesak FCT) flux-limiter for explicit alpha transport, shared by
both `VOF` and `DriftFlux` flows. Limits the anti-diffusive
face flux `phiAf` (high-order less low-order flux) so the explicit update
`α^{n+1} = α^n - dt/V · div(phiLf + phiAf)` stays bounded.

Logic:

  1. `mules_set_bounds!`: sets per-cell `alphaMax`, `alphaMin`
      Dispatched:
        - `VOF`     local neighbour extrema of `alpha_prev` between [0,1];
                    prevents isolated alpha=1 cells; preserves sharp interface.
        - `DriftFlux` hard `[0,1]` limit; must tolerate uniform alpha
                                without freezing the anti-diffusive drift flux.
  2. Build low-order α*, P+-
  3. Ratios: R+- = clamp(Q+-/P+-, 0, 1), Q+- from α* and the bounds.
  4. Per-face apply lambda_f (scales phiAf).

The predictor α* takes the low-order flux of every face, boundary faces included. A connection
(periodic pair) is limited as an interior face, with the cell across the seam; other boundary faces
carry no anti-diffusive flux.
"""
function mules_limit!(mp_model::AbstractMultiphase,
                      phiAf, alpha_prev, phiLf, sources,
                      Pplus, Pminus, alpha_star, Rplus, Rminus,
                      alphaMaxLocal, alphaMinLocal,
                      dt, mesh, config)
    (; cells, cell_nsign, cell_faces) = mesh
    BCs = config.boundaries.alpha
    n_cells = length(cells)

    # Required to prevent isolated alpha=1 cells
    mules_set_bounds!(mp_model, alphaMaxLocal, alphaMinLocal, alpha_prev, mesh, config.boundaries.alpha)

    launch!(_mmp_mules_cell_accum!, n_cells, cells, cell_faces, cell_nsign,
            alpha_prev, phiLf, phiAf, Pplus, Pminus, alpha_star, dt)
    launch!(_mmp_mules_boundary!, length(mesh.boundary_cells), cells, mesh.boundary_cells,
            mesh.boundary_cell_faces_range, mesh.boundary_cell_faces, phiLf, phiAf, Pplus, Pminus, alpha_star, dt)
    implicit_predictor!(alpha_star, sources, dt)

    launch!(_mmp_mules_ratios!, n_cells, cells, Pplus, Pminus, alpha_star,
            alphaMaxLocal, alphaMinLocal, Rplus, Rminus, _implicit_part(sources), dt)

    face_term!(mesh, phiAf, _mules_limited, BCs, phiAf, Rplus, Rminus)
end

function mules_set_bounds!(::DriftFlux, alphaMaxLocal, alphaMinLocal, alpha_prev, mesh, alpha_bcs)
    launch!(_mmp_mules_hard_bounds!, length(mesh.cells), alphaMaxLocal, alphaMinLocal)
end

function mules_set_bounds!(::VOF, alphaMaxLocal, alphaMinLocal, alpha_prev, mesh, alpha_bcs)
    (; cells, cell_faces, faces) = mesh
    launch!(_mmp_mules_stencil_bounds!, length(cells),
        cells, cell_faces, faces, alpha_prev, alphaMaxLocal, alphaMinLocal)
    connection_loop!(_mules_widen_bounds!, mesh, alpha_bcs, alpha_prev, alphaMaxLocal, alphaMinLocal)
end

@kernel inbounds=true function _mmp_mules_hard_bounds!(alphaMaxLocal, alphaMinLocal)
    i = @index(Global)
    TF = eltype(alphaMaxLocal.values)
    alphaMaxLocal[i] = one(TF)
    alphaMinLocal[i] = zero(TF)
end

@kernel inbounds=true function _mmp_mules_stencil_bounds!(
    cells::AbstractArray{Cell{TF,SV,UR}}, cell_faces, faces,
    alpha_prev, alphaMaxLocal, alphaMinLocal
) where {TF,SV,UR}
    i = @index(Global)
    (; faces_range) = cells[i]

    aMax = alpha_prev[i]
    aMin = alpha_prev[i]

    for fi in faces_range
        fID = cell_faces[fi]
        oc = faces[fID].ownerCells

        j = ifelse(oc[1] == i, oc[2], oc[1])

        aj = alpha_prev[j]
        aMax = max(aMax, aj)
        aMin = min(aMin, aj)
    end

    alphaMaxLocal[i] = min(one(TF),  aMax)
    alphaMinLocal[i] = max(zero(TF), aMin)
end

@kernel inbounds=true function _mmp_mules_cell_accum!(
    cells::AbstractArray{Cell{TF,SV,UR}}, cell_faces, cell_nsign,
    alpha_prev, phiLf, phiAf, Pplus, Pminus, alpha_star, dt
) where {TF,SV,UR}
    i = @index(Global)
    (; volume, faces_range) = cells[i]

    sum_L = zero(TF)
    sum_A_pos = zero(TF)
    sum_A_neg = zero(TF)

    for fi in faces_range
        fID   = cell_faces[fi]
        nsign = cell_nsign[fi]

        fL = phiLf[fID] * nsign
        fA = phiAf[fID] * nsign
        sum_L += fL

        if fA < zero(TF)
            sum_A_pos += -fA
        else
            sum_A_neg += fA
        end
    end

    alpha_star[i] = alpha_prev[i] - dt / volume * sum_L
    Pplus[i]  = sum_A_pos
    Pminus[i] = sum_A_neg
end

# a boundary cell adds the low-order flux of its boundary faces, and the anti-diffusive flux of its connections
@kernel inbounds=true function _mmp_mules_boundary!(cells, boundary_cells, ranges, bfaces,
    phiLf, phiAf, Pplus, Pminus, alpha_star, dt)
    j = @index(Global)
    cID = boundary_cells[j]
    TF = eltype(Pplus.values)
    sum_L, sum_A_pos, sum_A_neg = zero(TF), zero(TF), zero(TF)
    for k ∈ ranges[j]
        fID = bfaces[k]
        sum_L += phiLf[fID]
        fA = phiAf[fID]
        fA < zero(TF) ? (sum_A_pos += -fA) : (sum_A_neg += fA)
    end
    alpha_star[cID] -= dt / cells.volume[cID] * sum_L
    Pplus[cID] += sum_A_pos
    Pminus[cID] += sum_A_neg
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

# the low-order predictor with the sources: α* = (α* + Δt Su)/(1 - Δt Sp)
implicit_predictor!(alpha_star, ::Nothing, dt) = nothing
implicit_predictor!(alpha_star, s, dt) = @. alpha_star.values = (alpha_star.values + dt*s.Su.values)/(1 - dt*s.Sp.values)
_implicit_part(::Nothing) = nothing
_implicit_part(s) = s.Sp
# an implicit Sp scales the room α* leaves to its bounds by 1 - Δt Sp
@inline _room(q, ::Nothing, i, dt) = q
@inline _room(q, Sp, i, dt) = q*(1 - dt*Sp[i])

@kernel inbounds=true function _mmp_mules_ratios!(cells, Pplus, Pminus, alpha_star,
    alphaMaxLocal, alphaMinLocal, Rplus, Rminus, Sp, dt)
    i = @index(Global)
    TF = eltype(Pplus.values)
    volume = cells.volume[i]

    Pp = Pplus[i]; Pm = Pminus[i]
    Qp = _room(max(zero(TF), (alphaMaxLocal[i] - alpha_star[i])) * volume / dt, Sp, i, dt)
    Qm = _room(max(zero(TF), (alpha_star[i] - alphaMinLocal[i])) * volume / dt, Sp, i, dt)

    Rplus[i]  = Pp > eps(TF) ? clamp(Qp / Pp, zero(TF), one(TF)) : one(TF)
    Rminus[i] = Pm > eps(TF) ? clamp(Qm / Pm, zero(TF), one(TF)) : one(TF)
end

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
    cell_grad_magnitude!(mag_field, grad)

Cell-centred `|∇alpha|` from a gradient field, used as the |∇alpha|-weighted face
interpolation weight for kappa_f so that near wall cells with small |∇alpha| don't
ruin the surface-tension force.
"""
cell_grad_magnitude!(mag_field, grad) = launch!(_cell_grad_magnitude!, length(mag_field), mag_field, grad.result)

@kernel inbounds=true function _cell_grad_magnitude!(mag_field, grad_result)
    i = @index(Global)
    mag_field.values[i] = norm(grad_result[i])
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

function compute_DUmDt!(DUmDt, U, U_prev, gradU, dt)
    launch!(_compute_DUmDt!, length(DUmDt), DUmDt, U, U_prev, gradU.result, dt)
end

@kernel inbounds=true function _compute_DUmDt!(DUmDt, U, U_prev, gradU_result, dt)
    i = @index(Global)
    TF = value_type(U)

    dUdt = (U[i] - U_prev[i]) / dt

    ux = U.x[i]
    uy = U.y[i]
    uz = U.z[i]

    dudx = gradU_result.xx[i]
    dudy = gradU_result.xy[i]
    dudz = gradU_result.xz[i]

    dvdx = gradU_result.yx[i]
    dvdy = gradU_result.yy[i]
    dvdz = gradU_result.yz[i]

    dwdx = gradU_result.zx[i]
    dwdy = gradU_result.zy[i]
    dwdz = gradU_result.zz[i]

    conv_x = ux*dudx + uy*dudy + uz*dudz
    conv_y = ux*dvdx + uy*dvdy + uz*dvdz
    conv_z = ux*dwdx + uy*dwdy + uz*dwdz

    DUmDt[i] = dUdt + @SVector [conv_x, conv_y, conv_z]
end

function compute_Ur!(Ur, alpha, rho, g, DUmDt, rho1, rho2, mu1, d, tau_d)
    launch!(_compute_Ur!, length(Ur), Ur, alpha, rho, g, DUmDt, rho1, rho2, mu1, d, tau_d)
end

@kernel inbounds=true function _compute_Ur!(Ur, alpha, rho, g, DUmDt, rho1, rho2, mu1, d, tau_d)
    i = @index(Global)
    TF = eltype(rho.values)

    rho_m = rho[i]
    rho_c = rho1[i]
    rho_d = rho2[i]
    mu_c  = mu1[i]
    tau   = tau_d[i]

    Ur_mag = norm(Ur[i])
    Re_p   = rho_c * Ur_mag * d / (mu_c + eps(TF))

    f_drag = ifelse(
        Re_p < TF(1000),
        one(TF) + TF(0.15) * Re_p^TF(0.687),
        TF(0.0183) * Re_p
    )
    f_drag = max(f_drag, one(TF))

    a_eff    = g - DUmDt[i]
    buoyancy = (rho_d - rho_m) / (rho_d + eps(TF))

    U_dm = (tau / (f_drag + eps(TF))) * buoyancy * a_eff

    alpha_c = max(alpha[i], TF(1e-3))
    Ur[i] = U_dm / alpha_c
end

turbulent_dispersion!(Ur, alpha, ∇alpha, turbulence, Sc_t, config) =
    launch!(_turbulent_dispersion!, length(Ur), Ur, alpha, ∇alpha.result, turbulence.nut, Sc_t)
turbulent_dispersion!(Ur, alpha, ∇alpha, ::Union{Nothing,Declared{<:Laminar}}, Sc_t, config) = nothing

@kernel inbounds=true function _turbulent_dispersion!(Ur, alpha, gradA, nut, Sc_t)
    i = @index(Global)
    TF = eltype(alpha.values)

    alpha_c = alpha[i]
    alpha_c_safe = max(alpha_c, TF(1e-3))
    alpha_d_safe = max(one(TF) - alpha_c, TF(1e-3))

    D_t   = nut[i] / TF(Sc_t)
    denom = alpha_c_safe * alpha_d_safe + eps(TF)
    coef  = D_t / denom

    gx = gradA.x[i]
    gy = gradA.y[i]
    gz = gradA.z[i]

    Ur[i] = Ur[i] + @SVector [coef*gx, coef*gy, coef*gz]
end

function face_dot_Sf!(mesh, phidotf, phif)
    faces = mesh.faces
    launch!(_face_dot_Sf!, length(faces), phidotf, phif, faces)
end

@kernel inbounds=true function _face_dot_Sf!(phidotf, phif, faces)
    i = @index(Global)
    (; area, normal) = faces[i]
    phidotf[i] = area * (phif.x[i]*normal[1] + phif.y[i]*normal[2] + phif.z[i]*normal[3])
end


@inline function _slip_coeff(alphaf, rhof, rho1f, rho2f, i, TF)
    af = alphaf[i]
    (af * (one(TF) - af) * (rho1f[i] + rho2f[i])) / (rhof[i] + eps(TF))
end

function div_slip_outer!(mesh, vector::VectorField, alphaf, rhof, rho1f, rho2f, Urf)
    (; cells, cell_nsign, cell_faces, faces) = mesh

    launch!(div_slip_outer_kernel!, length(cells),
        cells, cell_faces, cell_nsign, faces, vector, alphaf, rhof, rho1f, rho2f, Urf)

    launch!(div_slip_outer_boundary_kernel!, length(mesh.boundary_cells),
        faces, cells, vector, alphaf, rhof, rho1f, rho2f, Urf,
        mesh.boundary_cells, mesh.boundary_cell_faces_range, mesh.boundary_cell_faces)
end

@kernel inbounds=true function div_slip_outer_kernel!(cells::AbstractArray{Cell{TF,SV,UR}}, cell_faces, cell_nsign, faces, vector, alphaf, rhof, rho1f, rho2f, Urf) where {TF,SV,UR}
    i = @index(Global)

    @inbounds begin
        (; volume, faces_range) = cells[i]

        reduction_x = zero(TF)
        reduction_y = zero(TF)
        reduction_z = zero(TF)

        for fi ∈ faces_range
            fID = cell_faces[fi]
            nsign = cell_nsign[fi]
            (; area, normal) = faces[fID]

            ux = Urf.x[fID]
            uy = Urf.y[fID]
            uz = Urf.z[fID]

            coeff = _slip_coeff(alphaf, rhof, rho1f, rho2f, fID, TF)
            w = coeff * (ux*normal[1] + uy*normal[2] + uz*normal[3]) * area * nsign

            reduction_x += w * ux
            reduction_y += w * uy
            reduction_z += w * uz
        end

        vector.x[i] = reduction_x / volume
        vector.y[i] = reduction_y / volume
        vector.z[i] = reduction_z / volume
    end
end

# one work item per boundary cell adds its faces in face order (deterministic)
@kernel function div_slip_outer_boundary_kernel!(faces, cells, vector, alphaf, rhof, rho1f, rho2f, Urf,
    boundary_cells, boundary_cell_faces_range, boundary_cell_faces)
    j = @index(Global)

    @inbounds begin
        TF = value_type(Urf)
        cID = boundary_cells[j]
        volume = cells.volume[cID]
        for k ∈ boundary_cell_faces_range[j]
            i = boundary_cell_faces[k]
            area, normal = faces.area[i], faces.normal[i]

            ux = Urf.x[i]
            uy = Urf.y[i]
            uz = Urf.z[i]

            coeff = _slip_coeff(alphaf, rhof, rho1f, rho2f, i, TF)
            w = coeff * (ux*normal[1] + uy*normal[2] + uz*normal[3]) * area / volume

            vector.x.values[cID] += w * ux
            vector.y.values[cID] += w * uy
            vector.z.values[cID] += w * uz
        end
    end
end

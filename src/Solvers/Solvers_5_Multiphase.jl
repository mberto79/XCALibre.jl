export multiphase!

multiphase!(model, config; pref=nothing, ncorrectors=0, inner_loops=2, kwargs...) =
    run!(model, config; algorithm=MULTIPHASE(; pref, inner_loops), kwargs...)

# two-phase VOF or mixture flow of today's Multiphase fluid: MULES for alpha, then a p_rgh PISO step
@kwdef struct MULTIPHASE{P} <: AbstractAlgorithm
    pref::P = nothing
    inner_loops::Int = 3
end

built_on(::Type{<:MULTIPHASE}) = :flow
slots(::Type{<:MULTIPHASE}) = (BeforeFlow(), AfterPhase(), AfterFlow())
default_algorithm(::Multiphase, ::Transient) = MULTIPHASE()
# MULES overwrites its own copy of alpha, so repeated passes would compound
max_outer_loops(::Type{<:MULTIPHASE}) = 1
step_dt(solver::Bound{<:MULTIPHASE}) = time_step(solver.dt_control)
update_models!(solver::Bound{<:MULTIPHASE}, ::AfterFlow) = _update_turbulence!(solver)

multiphase_extras(::VOF, mesh) = ()

function multiphase_extras(::Mixture, mesh)
    div_slip_momentum = VectorField(mesh)
    return (div_slip_momentum,)
end

function setup(algorithm::MULTIPHASE, state)
    (; model, config) = state
    (; solvers, schemes, runtime, hardware, boundaries) = config
    (; backend) = hardware
    (; U, p) = model.momentum
    (; alpha, alphaf, rho, rhof, nu, nuf, p_rgh, p_rghf) = model.fluid
    mp_model = model.fluid.model
    phases = model.fluid.phases
    main = model.fluid.volume_fraction
    secondary = 3 - main
    mesh = model.domain
    TF = value_type(mesh)
    n_cells = length(mesh.cells)

    bindings, ∇p_rgh, gradU = flow_bindings(state, (; U, p_rgh); pf=p_rghf)
    grad!(∇p_rgh)

    mdotf = FaceScalarField(mesh)
    rhoPhi = FaceScalarField(mesh)
    rDf = FaceScalarField(mesh)
    initialise!(rDf, 1.0)
    nueff = FaceScalarField(mesh)
    mueff = FaceScalarField(mesh)
    divHv = ScalarField(mesh)
    phi_g = VectorField(mesh)
    phi_gf = FaceScalarField(mesh)
    extra_models = multiphase_extras(mp_model, mesh)

    mules = (
        alpha_prev    = ScalarField(mesh),
        div_alpha     = ScalarField(mesh),
        div_mdotf     = ScalarField(mesh),
        alpha_fluxf   = FaceScalarField(mesh),
        alphaf_upwind = FaceScalarField(mesh),
        alphaf_HO     = FaceScalarField(mesh),
        phiLf         = FaceScalarField(mesh),
        phiHf         = FaceScalarField(mesh),
        phiAf         = FaceScalarField(mesh),
        Pplus         = ScalarField(mesh),
        Pminus        = ScalarField(mesh),
        alpha_star    = ScalarField(mesh),
        Rplus         = ScalarField(mesh),
        Rminus        = ScalarField(mesh),
        alphaMaxLocal = ScalarField(mesh),
        alphaMinLocal = ScalarField(mesh),
    )

    blend_properties!(rho, alpha, phases[main].rho[1], phases[secondary].rho[1])
    blend_properties!(rhof, alphaf, phases[main].rho[1], phases[secondary].rho[1])
    blend_properties!(nuf, alphaf, phases[main].mu[1] / phases[main].rho[1], phases[secondary].mu[1] / phases[secondary].rho[1])
    @. mueff.values = rhof.values * nueff.values

    gh = model.fluid.physics_properties.gravity.gh
    ghf = model.fluid.physics_properties.gravity.ghf
    g = model.fluid.physics_properties.gravity.g
    compute_gh!(gh, g, config)
    compute_ghf!(ghf, g, config)
    on_geometry!(state.region, () -> (compute_gh!(gh, g, config); compute_ghf!(ghf, g, config)))


    rho_prev = ScalarField(mesh)
    U_terms = Time(rho, U) + Divergence(rhoPhi, U) -
        viscous_stress(state, mueff, U, cell_mueff(rho, nu, model.turbulence))
    U_eqn = Equation(mp_model isa Mixture ? U_terms == -Source(extra_models[1]) : U_terms == 0;
        name=:U, region=state.region, bcs=boundaries.U, schemes=schemes.U, solver=solvers.U, runtime,
        bindings, rho_old=rho_prev)

    # p_rgh takes the pressure schemes; it is not under-relaxed
    p_eqn = Equation(-Laplacian(rDf, p_rgh) == -Source(divHv);
        name=:p_rgh, region=state.region, bcs=boundaries.p_rgh, schemes=schemes.p, solver=solvers.p_rgh, runtime,
        relaxation=nothing)

    turbulenceModel, config = initialise(model.turbulence, model, mdotf, p_eqn, config; region=state.region)

    div_Hv = Div(mdotf; mesh, result=divHv)
    nueff = FaceScalarField(mesh) # the solver's own: the one above only seeds mueff
    S = StrainRate(gradU, T(gradU), U)

    # Aux fields for discretisation consistency
    ∇p_rghf_deconstructed = FaceScalarField(mesh)
    ∇p_rghf_reconstructed = VectorField(mesh)
    pressure_force_face   = FaceScalarField(mesh)
    moments = KernelAbstractions.allocate(backend, TF, n_cells, 9)

    rho1_val = phases[main].rho[1]
    rho2_val = phases[secondary].rho[1]
    mu1_val  = phases[main].mu[1]
    mu2_val  = phases[secondary].mu[1]

    rho1f = FaceScalarField(mesh); initialise!(rho1f, rho1_val)
    rho2f = FaceScalarField(mesh); initialise!(rho2f, rho2_val)

    ∇alpha  = Grad(alpha, schemes.alpha; region=state.region, bcs=boundaries.alpha, buffer=alphaf)
    ∇alphaf = FaceVectorField(mesh)

    mixture = if mp_model isa Mixture
        diameter = mp_model.diameter
        tau_d = (rho2_val * diameter^2) / (18.0 * mu1_val + eps()) # assumes constant values for now
        Ur, Urf = VectorField(mesh), FaceVectorField(mesh)
        (; div_slip_momentum=extra_models[1], Sc_t=0.7, g_vec=g, diameter,
            tau_d_field=ConstantScalar(tau_d), U_prev=VectorField(mesh), DUmDt=VectorField(mesh),
            Ur, Urf, ∇Ur=Grad(Ur; region=state.region, bcs=Prefilled(), buffer=Urf),
            ∇U=Grad(U; region=state.region, scheme=schemes.U.gradient, bcs=boundaries.U))
    else
        nothing
    end
    C_alpha = mp_model isa VOF ? mp_model.cAlpha : 0.0
    vof = if mp_model isa VOF
        (; nhatf_prep=FaceVectorField(mesh), kappa=ScalarField(mesh), grad_alpha_mag=ScalarField(mesh))
    else
        nothing
    end
    sigma = mp_model isa VOF ? mp_model.sigma : zero(TF)
    kappaf = mp_model isa VOF ? FaceScalarField(mesh) : ConstantScalar(zero(TF))

    phirf  = FaceScalarField(mesh)
    Urdotf = FaceScalarField(mesh)
    Hv     = VectorField(mesh)
    Uface  = FaceView(U; region=state.region, bcs=boundaries.U, buffer=model.momentum.Uf)
    Hvface = FaceView(Hv; region=state.region, bcs=boundaries.U)
    rD     = ScalarField(mesh)
    tflux = TimeFlux(U_eqn, mesh, boundaries.U)
    dt_control = TimeStepControl((ConvectiveCo(), InterfaceCo(alpha, mdotf)), model, config)

    (; model, config, mp_model, U, p, mdotf, rhoPhi, rDf, nueff, mueff,
        divHv, phi_g, phi_gf, mules, gh, ghf, gradU, rho_prev, U_eqn, p_eqn, ∇p_rgh,
        turbulenceModel, div_Hv, S, ∇p_rghf_deconstructed, ∇p_rghf_reconstructed,
        pressure_force_face, moments, rho1_val, rho2_val, mu1_val, mu2_val, rho1f, rho2f, ∇alpha,
        ∇alphaf, mixture, C_alpha, vof, sigma, kappaf, phirf, Urdotf, Hv, Uface, Hvface, rD, tflux,
        dt_control)
end

function start!(solver::Bound{<:MULTIPHASE})
    (; model, config, mdotf, rhoPhi, nueff, mueff, gradU, Uface) = solver
    mesh = model.domain
    (; rhof, nuf) = model.fluid
    first_flux!(mdotf, model.momentum, mesh, Uface)
    @. rhoPhi.values = mdotf.values * rhof.values
    prime_face_nut!(model, config.boundaries, config)
    update_nueff!(nueff, nuf, model.turbulence)
    @. mueff.values  = rhof.values * nueff.values
    grad!(gradU) # for the stress term of the first time step
    nothing
end

function iterate!(solver::Bound{<:MULTIPHASE})
    (; model, config, mp_model, U, p, mdotf, rhoPhi, rDf, nueff, mueff, phi_g, phi_gf, mules, gh,
        ghf, rho_prev, U_eqn, p_eqn, ∇p_rgh, div_Hv, ∇p_rghf_deconstructed, ∇p_rghf_reconstructed,
        pressure_force_face, moments, rho1_val, rho2_val, mu1_val, mu2_val, rho1f, rho2f, ∇alpha,
        ∇alphaf, mixture, C_alpha, vof, sigma, kappaf, phirf, Urdotf, Hv, Hvface, rD, tflux) = solver
    (; alpha_prev, div_alpha, div_mdotf, alpha_fluxf,
       alphaf_upwind, alphaf_HO, phiLf, phiHf, phiAf,
       Pplus, Pminus, alpha_star, Rplus, Rminus,
       alphaMaxLocal, alphaMinLocal) = mules
    (; nuf, rho, rhof, alpha, alphaf, p_rgh) = model.fluid
    (; boundaries) = config
    (; pref, inner_loops) = solver.params
    phases = model.fluid.phases
    main = model.fluid.volume_fraction
    secondary = 3 - main
    clock = solver.region.clock
    time, dt = clock.time, clock.dt

    @. rho_prev.values = rho.values
    begin_time_flux!(tflux, mdotf, U, rho, rhof, dt) # old levels before the alpha update
    update_models!(solver, BeforeFlow())

    if mp_model isa Mixture
        (; U_prev, ∇U, DUmDt, Ur, Urf, ∇Ur, g_vec, diameter, tau_d_field, Sc_t) = mixture
        @. U_prev.x.values = U.x.values
        @. U_prev.y.values = U.y.values
        @. U_prev.z.values = U.z.values
        grad!(∇U)
        grad!(∇alpha)
        compute_DUmDt!(DUmDt, U, U_prev, ∇U, dt, config)
        compute_Ur!(Ur, alpha, rho, g_vec, DUmDt,
                    phases[main].rho, phases[secondary].rho, phases[main].mu,
                    diameter, tau_d_field, config)
        turbulent_dispersion!(Ur, alpha, ∇alpha, model.turbulence, Sc_t, config)
        drift_face_velocity!(Urf, Ur, ∇Ur, mdotf, boundaries.U, config)
        face_dot_Sf!(Urdotf, Urf, config)
    end

    # Bounded alpha eqn. transport via MULES
    advance_alpha!(model, mp_model, ∇alpha, ∇alphaf, mdotf,
                   alpha_prev, alphaf_upwind, alphaf_HO, phirf, Urdotf, phiLf, phiHf, phiAf,
                   alpha_fluxf, div_alpha, div_mdotf,
                   Pplus, Pminus, alpha_star, Rplus, Rminus,
                   alphaMaxLocal, alphaMinLocal, C_alpha, dt, time, config)

    # Mixture property update from the new alpha
    update_mixture_properties!(model, alpha_fluxf, mdotf, rhoPhi, nueff, mueff,
                               rho1_val, rho2_val, mu1_val, mu2_val, config)

    # Interface curvature for surface tension (VOF only)
    mp_model isa VOF && update_curvature!(model, ∇alpha, ∇alphaf, vof.nhatf_prep, vof.kappa,
        kappaf, vof.grad_alpha_mag, time, config)

    # Drift flux divergence (Mixture only)
    mp_model isa Mixture &&
        div_slip_outer!(mixture.div_slip_momentum, alphaf, rhof, rho1f, rho2f, mixture.Urf, config)
    update_models!(solver, AfterPhase())

    well_balanced_pressure_grad!(
        ∇p_rgh.result, pressure_force_face,
        p_rgh, rho, ghf, model.domain, moments, config;
        sigma=sigma, kappaf=kappaf, alpha=alpha)

    solve!(U_eqn, -∇p_rgh)

    face_coefficient!(rDf, rD, U_eqn, boundaries.U)

    for i ∈ 1:inner_loops
        H!(Hv, U_eqn)
        flux!(mdotf, Hvface)
        time_flux!(tflux, mdotf, rD, boundaries.U, time, config; rhof=rhof)
        phi_gf!(phi_gf, rho, ghf, rDf, model, config)
        mp_model isa VOF && surface_tension_flux!(rDf, sigma, kappaf, alpha, phi_gf, config)
        reconstruct!(phi_g, phi_gf, moments, config)
        @. mdotf.values += phi_gf.values
        div!(div_Hv)

        solve!(p_eqn; reference=pref)

        grad!(∇p_rgh)
        correct_mass_flux!(mdotf, p_eqn, config)
        pressure_grad!(p_rgh, ∇p_rghf_deconstructed, phi_gf, rDf, config)
        reconstruct!(∇p_rghf_reconstructed, ∇p_rghf_deconstructed, moments, config)
        correct_velocity_rgh!(U, Hv, ∇p_rghf_reconstructed, rD, config)
    end

    @. p.values = p_rgh.values + (rho.values * gh.values)

    update_models!(solver, AfterFlow())
    update_nueff!(nueff, nuf, model.turbulence)
    @. mueff.values = rhof.values * nueff.values
    update_time_step!(solver.dt_control, model, config, clock.step + 1) # dt of the next step
end

# NEW SECTION: interface Courant number Σ|ṁf|/V in cells near the interface, held to maxAlphaCo

struct InterfaceCo{A,F} <: CourantCriterion
    alpha::A
    mdotf::F
end

target_courant(::InterfaceCo, mode) = mode.maxAlphaCo

function courant_rate!(rate, c::InterfaceCo, model, config)
    (; cells, cell_faces, boundary_cells, boundary_cell_faces_range, boundary_cell_faces) = model.domain
    launch!(_interface_rate!, length(rate), rate, c.alpha, c.mdotf, cells, cell_faces)
    launch!(_interface_rate_boundary!, length(boundary_cells), rate, c.alpha, c.mdotf, cells,
        boundary_cells, boundary_cell_faces_range, boundary_cell_faces)
end

@kernel function _interface_rate!(rate, alpha, mdotf, cells, cell_faces)
    i = @index(Global)
    @inbounds begin
        flux = zero(eltype(rate))
        for k ∈ cells[i].faces_range
            flux += abs(mdotf[cell_faces[k]])
        end
        rate[i] = nearInterface(alpha[i]) * flux / cells[i].volume
    end
end

@kernel inbounds=true function _interface_rate_boundary!(rate, alpha, mdotf, cells, boundary_cells, ranges, bfaces)
    j = @index(Global)
    cID = boundary_cells[j]
    flux = zero(eltype(rate))
    for k ∈ ranges[j]
        flux += abs(mdotf[bfaces[k]])
    end
    rate[cID] += nearInterface(alpha[cID]) * flux / cells.volume[cID]
end

@inline nearInterface(alpha) = ifelse((alpha > 0.01) & (alpha < 0.99), one(alpha), zero(alpha))



function advance_alpha!(model, mp_model, ∇alpha, ∇alphaf, mdotf,
                        alpha_prev, alphaf_upwind, alphaf_HO, phirf, Urdotf, phiLf, phiHf, phiAf,
                        alpha_fluxf, div_alpha, div_mdotf,
                        Pplus, Pminus, alpha_star, Rplus, Rminus,
                        alphaMaxLocal, alphaMinLocal, C_alpha, dt, time, config)
    (; alpha, alphaf) = model.fluid
    (; schemes, boundaries) = config
    mesh = model.domain

    @. alpha_prev.values = alpha.values

    grad!(∇alpha)

    alpha_compression_flux!(mp_model, phirf, ∇alphaf, ∇alpha, mdotf, C_alpha, config)

    interpolate_upwind_periodic!(alphaf_upwind, alpha, mdotf, boundaries.alpha, time, config)
    interpolate_vanleer_periodic!(alphaf_HO, alpha, ∇alpha, mdotf, boundaries.alpha, time, config)

    @. phiLf.values = mdotf.values * alphaf_upwind.values

    high_order_alpha_flux!(mp_model, phiHf, mdotf, alphaf_HO, alphaf_upwind, phirf, Urdotf)

    @. phiAf.values = phiHf.values - phiLf.values

    zero_boundary_faces!(phiAf, boundaries.alpha)

    mules_limit!(mp_model,
                 phiAf, alpha_prev, phiLf,
                 Pplus, Pminus, alpha_star, Rplus, Rminus,
                 alphaMaxLocal, alphaMinLocal,
                 dt, mesh, config)

    @. alpha_fluxf.values = phiLf.values + phiAf.values
    div!(Div(alpha_fluxf; mesh=model.domain, result=div_alpha))
    div!(Div(mdotf; mesh=model.domain, result=div_mdotf))
    @. alpha.values = alpha_prev.values -
        dt * (div_alpha.values - alpha_prev.values * div_mdotf.values)

    interpolate_vanleer_periodic!(alphaf, alpha, ∇alpha, mdotf, boundaries.alpha, time, config)
    return nothing
end

# van Leer face value with boundary values; a periodic pair takes the cell across the seam
function interpolate_vanleer_periodic!(phif, phi, grad, mdotf, BCs, time, config)
    interpolate_vanleer!(phif, phi, grad, mdotf, config)
    correct_boundaries!(phif, phi, BCs, time, config)
    vanleer_periodic!(phif, phi, grad, mdotf, BCs)
end

# drift face velocity: van Leer, none through a boundary face but a periodic pair (gradient from the pair's value)
function drift_face_velocity!(Urf, Ur, ∇Ur, mdotf, BCs, config)
    interpolate_periodic!(Urf, Ur, BCs)
    grad!(∇Ur)
    interpolate_vanleer!(Urf, Ur, ∇Ur, mdotf, config)
    zero_boundary_faces!(Urf, BCs)
    vanleer_periodic!(Urf, Ur, ∇Ur, mdotf, BCs)
end

function vanleer_periodic!(phif, phi, grad, mdotf, BCs)
    (; faces, cells) = phif.mesh
    for BC ∈ BCs
        BC isa PeriodicParent || continue
        launch!(_vanleer_periodic!, length(BC.IDs_range), phif, phi, grad, mdotf, faces, cells,
            BC.IDs_range, BC.value.face_map, BC.value.transform.distance)
    end
end

# projects the upwind gradient on the vector between the pair's cells, as an interior face does
@kernel inbounds=true function _vanleer_periodic!(phif, phi, grad, mdotf, faces, cells, IDs_range, face_map, distance)
    i = @index(Global)
    fID = IDs_range[i]
    pfID = face_map[i]
    cID = faces.ownerCells[fID][1]
    pcID = faces.ownerCells[pfID][1]
    d = (cells.centre[pcID] - distance) - cells.centre[cID]
    uID, dID, s = mdotf[fID] >= 0 ? (cID, pcID, 1) : (pcID, cID, -1)
    phi_U = phi[uID]
    v = _vanleer_value(phi_U, phi[dID] - phi_U, 2*s*_project(grad[uID], d))
    phif[fID] = v
    phif[pfID] = v
end

function alpha_compression_flux!(::VOF, phirf, ∇alphaf, ∇alpha, mdotf, C_alpha, config)
    interpolate_periodic!(∇alphaf, ∇alpha.result, config.boundaries.alpha)
    compression_flux!(phirf, ∇alphaf, mdotf, C_alpha, config)
end
alpha_compression_flux!(::Mixture, phirf, ∇alphaf, ∇alpha, mdotf, C_alpha, config) = nothing

# This needs to be generalised as part of a more comprehensive high-order scheme implementation
high_order_alpha_flux!(::VOF, phiHf, mdotf, alphaf_HO, alphaf_upwind, phirf, Urdotf) =
    @. phiHf.values = mdotf.values * alphaf_HO.values +
                        phirf.values * alphaf_HO.values * (1.0 - alphaf_HO.values)

high_order_alpha_flux!(::Mixture, phiHf, mdotf, alphaf_HO, alphaf_upwind, phirf, Urdotf) =
    @. phiHf.values = mdotf.values * alphaf_HO.values -
                        Urdotf.values * alphaf_upwind.values * (1.0 - alphaf_upwind.values)


# This needs to be turned into a fused kernel for performance
function update_mixture_properties!(model, alpha_fluxf, mdotf, rhoPhi, nueff, mueff,
                                    rho1_val, rho2_val, mu1_val, mu2_val, config)
    (; rho, rhof, nu, nuf, alpha, alphaf) = model.fluid

    blend_properties!(rho,  alpha,  rho1_val, rho2_val)
    blend_properties!(rhof, alphaf, rho1_val, rho2_val)
    blend_mixture_nu!(nu,  alpha,  rho,  mu1_val, mu2_val)
    blend_mixture_nu!(nuf, alphaf, rhof, mu1_val, mu2_val)

    update_nueff!(nueff, nuf, model.turbulence)
    @. mueff.values  = rhof.values * nueff.values

    blend_rhoPhi!(model.fluid.model, rhoPhi, alpha_fluxf, mdotf, rhof, rho1_val, rho2_val)
    return nothing
end

blend_rhoPhi!(::Mixture, rhoPhi, alpha_fluxf, mdotf, rhof, rho1_val, rho2_val) =
    @. rhoPhi.values = mdotf.values * rhof.values

blend_rhoPhi!(::VOF, rhoPhi, alpha_fluxf, mdotf, rhof, rho1_val, rho2_val) =
    @. rhoPhi.values = alpha_fluxf.values * (rho1_val - rho2_val) + mdotf.values * rho2_val



function update_curvature!(model, ∇alpha, ∇alphaf, nhatf_prep, kappa, kappaf,
                           grad_alpha_mag, time, config)
    (; alpha, alphaf) = model.fluid
    (; schemes, boundaries) = config
    grad!(∇alpha)
    interpolate_periodic!(∇alphaf, ∇alpha.result, boundaries.alpha)
    nhat_prep!(nhatf_prep, alpha, ∇alphaf, config)
    div!(Div(nhatf_prep; mesh=model.domain, result=kappa))
    cell_grad_magnitude!(grad_alpha_mag, ∇alpha, config)
    interpolate_weighted!(kappaf, kappa, grad_alpha_mag, config)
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

"""
    blend_mixture_nu!(nu_field, alpha_field, rho_field, mu_0, mu_1)

Mixture kinematic viscosity built from dynamic viscosity field:

    nu = (mu_0 * alpha + mu_1 * (1 - alpha)) / rho_blend
"""
function blend_mixture_nu!(nu_field, alpha_field, rho_field, mu_0, mu_1)
    @. nu_field.values = (mu_0 * alpha_field.values + mu_1 * (1.0 - alpha_field.values)) / rho_field.values
    nothing
end


"""
    compute_gh!(gh, g, config)

Computes `g . x` at cell centres. Used for hydrostatic pressure reconstruction.
"""
function compute_gh!(gh, g, config)
    cells = gh.mesh.cells
    launch!(_compute_gh!, length(gh), gh, g, cells)
end
@kernel inbounds=true function _compute_gh!(gh, g, cells)
    i = @index(Global)
    (; centre) = cells[i]
    gh[i] = (g ⋅ centre)
end


"""
    compute_ghf!(ghf, g, config)

Computes `g . x` at face centres.
"""
function compute_ghf!(ghf, g, config)
    faces = ghf.mesh.faces
    launch!(_compute_ghf!, length(ghf), ghf, g, faces)
end
@kernel inbounds=true function _compute_ghf!(ghf, g, faces)
    i = @index(Global)
    (; centre) = faces[i]
    ghf[i] = (g ⋅ centre)
end



"""
    phi_gf!(phi_gf, rho, ghf, rDf, model, config)

Builds the gravity (buoyancy) contribution to the face mass flux. On each
face computes

    phi_gf[f] = -ghf[f] · area · snGrad(rho) · rDf[f]

It is summed into `mdotf` before the pressure solve and reconstructed to
a cell vector (`phi_g`) for the velocity correction. A face with 
no density jump (single-phase region) contributes zero.
"""
phi_gf!(phi_gf, rho, ghf, rDf, model, config) =
    face_term!(phi_gf, _gravity_flux, config.boundaries.p_rgh, rho, ghf, rDf)

@inline _gravity_flux(fID, c1, c2, delta, faces, rho, ghf, rDf) =
    -ghf[fID] * (faces.area[fID] * (rho[c2] - rho[c1]) / delta) * rDf[fID]

"""
    pressure_grad!(p_rgh, ∇p_rghf_deconstructed, phi_gf, rDf, config)

Builds the face-normal pressure-gradient field used to correct the cell
velocity (Rhie-Chow consistent). On each face computes

    ∇p_rghf_deconstructed[f] = (phi_gf[f] - snGrad(p_rgh)·area·rDf[f]) / (rDf[f])

The result is a face scalar later reconstructed to a cell vector (`reconstruct!`) 
and fed to `correct_velocity_rgh!`.
"""
pressure_grad!(p_rgh, ∇p_rghf_deconstructed, phi_gf, rDf, config) =
    face_term!(∇p_rghf_deconstructed, _pressure_grad_face, config.boundaries.p_rgh, p_rgh, phi_gf, rDf)

@inline function _pressure_grad_face(fID, c1, c2, delta, faces, p_rgh, phi_gf, rDf)
    face_grad = faces.area[fID] * (p_rgh[c2] - p_rgh[c1]) / delta
    (phi_gf[fID] - (face_grad * rDf[fID])) / (rDf[fID] + eps())
end

# NEW SECTION: face terms that difference the two cells of a face

# buf = term(fID, c1, c2, delta, faces, args...) on every face (c1 = c2 on a boundary face); a periodic
# pair takes the cell across the seam and the pair's cell distance, as its Laplacian does, and its
# partner face `partner` of that value (`-` for a flux, `identity` for a face value)
function face_term!(buf, term, BCs, args...; partner=-)
    (; faces, cells) = buf.mesh
    launch!(_face_term!, length(faces), buf, term, faces, args)
    for BC ∈ BCs
        BC isa PeriodicParent || continue
        launch!(_face_term_periodic!, length(BC.IDs_range), buf, term, partner, faces, cells,
            BC.IDs_range, BC.value.face_map, BC.value.transform.distance, args)
    end
    nothing
end

@kernel inbounds=true function _face_term!(buf, term, faces, args)
    fID = @index(Global)
    c1, c2 = faces.ownerCells[fID]
    buf[fID] = term(fID, c1, c2, faces.delta[fID], faces, args...)
end

@kernel inbounds=true function _face_term_periodic!(buf, term, partner, faces, cells, IDs_range, face_map, distance, args)
    i = @index(Global)
    fID = IDs_range[i]
    pfID = face_map[i]
    cID = faces.ownerCells[fID][1]
    pcID = faces.ownerCells[pfID][1]
    _, Δ = periodic_face_distance(faces, cells, fID, cID, pcID, distance)
    v = term(fID, cID, pcID, Δ, faces, args...)
    buf[fID] = v
    buf[pfID] = partner(v)
end

"""
    correct_velocity_rgh!(U, Hv, ∇p, rD, config)

Slightly modified version of `correct_velocity!` for convenience.
"""
function correct_velocity_rgh!(U, Hv, ∇p, rD, config)
    launch!(_correct_velocity_rgh!, length(U), U, Hv, ∇p, rD)
end
@kernel function _correct_velocity_rgh!(U, Hv, ∇p, rD)
    i = @index(Global)

    @uniform begin
        Ux, Uy, Uz = U.x, U.y, U.z
        Hvx, Hvy, Hvz = Hv.x, Hv.y, Hv.z
        dpdx, dpdy, dpdz = ∇p.x, ∇p.y, ∇p.z
        rDvalues = rD.values
    end

    @inbounds begin
        rDvalues_i = rDvalues[i]
        Ux[i] = Hvx[i] + dpdx[i] * rDvalues_i
        Uy[i] = Hvy[i] + dpdy[i] * rDvalues_i
        Uz[i] = Hvz[i] + dpdz[i] * rDvalues_i
    end
end

"""
    reconstruct!(phi::VectorField, psif::FaceScalarField, moments, config)

Least-squares reconstruction of a cell-centred vector field `phi` from a
face-normal scalar field `psif`. Both internal and boundary faces contribute to
the least-squares system. `moments` is a preallocated `(ncells, 9)` scratch
array. Required for discretisation consistency.

"""
function reconstruct!(phi::VectorField, psif::FaceScalarField, moments, config)
    mesh = phi.mesh
    (; cells, cell_faces, faces) = mesh

    ndrange = length(cells)
    launch!(_reconstruct_internal_moments!, ndrange, cells, cell_faces, faces, psif, moments)

    n_boundary_cells = length(mesh.boundary_cells)
    if n_boundary_cells > 0
        # psif is 0 on non-periodic boundary faces for the multiphase callers, which makes this the constraint n_b⋅u = 0; potential_flow! passes a real boundary flux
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


# zero on boundary faces; a periodic pair is an interior face
function zero_boundary_faces!(phif, BCs)
    for BC ∈ BCs
        BC isa Union{PeriodicParent,Periodic} || _zero_faces!(phif, BC.IDs_range)
    end
end
_zero_faces!(phif::FaceScalarField, r) = fill!(view(phif.values, r), 0)
_zero_faces!(psif::FaceVectorField, r) = foreach(c -> _zero_faces!(c, r), (psif.x, psif.y, psif.z))


"""
    mules_limit!(mp_model::AbstractMultiphaseModel,
                 phiAf, alpha_prev, phiLf,
                 Pplus, Pminus, alpha_star, Rplus, Rminus,
                 alphaMaxLocal, alphaMinLocal,
                 dt, mesh, config)

Unified MULES (Zalesak FCT) flux-limiter for explicit alpha transport, shared by
both `VOF` and `Mixture` sub models. Limits the anti-diffusive
face flux `phiAf = phiHf - phiLf` so the explicit update
`α^{n+1} = α^n - dt/V · div(phiLf + phiAf)` stays bounded.

Logic:

  1. `mules_set_bounds!`: sets per-cell `alphaMax`, `alphaMin`
      Dispatched:
        - `VOF`     local neighbour extrema of `alpha_prev` between [0,1];
                    prevents isolated alpha=1 cells; preserves sharp interface.
        - `Mixture` hard `[0,1]` limit; must tolerate uniform alpha
                                without freezing the anti-diffusive drift flux.
  2. Build low-order α*, P+-
  3. Ratios: R+- = clamp(Q+-/P+-, 0, 1), Q+- from α* and the bounds.
  4. Per-face apply lambda_f (scales phiAf).

The predictor α* takes the low-order flux of every face, boundary faces included. A periodic
pair is limited as an interior face, with the cell across the seam; other boundary faces carry
no anti-diffusive flux.
"""
function mules_limit!(mp_model::AbstractMultiphaseModel,
                      phiAf, alpha_prev, phiLf,
                      Pplus, Pminus, alpha_star, Rplus, Rminus,
                      alphaMaxLocal, alphaMinLocal,
                      dt, mesh, config)
    (; cells, cell_nsign, cell_faces, faces) = mesh
    BCs = config.boundaries.alpha
    n_cells = length(cells)

    # Required to prevent isolated alpha=1 cells
    mules_set_bounds!(mp_model, alphaMaxLocal, alphaMinLocal, alpha_prev, mesh, config)

    launch!(_mmp_mules_cell_accum!, n_cells, cells, cell_faces, cell_nsign,
            alpha_prev, phiLf, phiAf, Pplus, Pminus, alpha_star, dt)
    launch!(_mmp_mules_boundary!, length(mesh.boundary_cells), cells, mesh.boundary_cells,
            mesh.boundary_cell_faces_range, mesh.boundary_cell_faces, phiLf, phiAf, Pplus, Pminus, alpha_star, dt)
    for BC ∈ BCs
        BC isa Union{PeriodicParent,Periodic} || continue
        launch!(_mmp_mules_periodic_bounds!, length(BC.IDs_range), faces, BC.IDs_range, BC.value.face_map,
            alpha_prev, alphaMaxLocal, alphaMinLocal)
    end

    launch!(_mmp_mules_ratios!, n_cells, cells, Pplus, Pminus, alpha_star,
            alphaMaxLocal, alphaMinLocal, Rplus, Rminus, dt)

    face_term!(phiAf, _mules_limited, BCs, phiAf, Rplus, Rminus)
end

function mules_set_bounds!(::Mixture, alphaMaxLocal, alphaMinLocal, alpha_prev, mesh, config)
    launch!(_mmp_mules_hard_bounds!, length(mesh.cells), alphaMaxLocal, alphaMinLocal)
end

function mules_set_bounds!(::VOF, alphaMaxLocal, alphaMinLocal, alpha_prev, mesh, config)
    (; cells, cell_faces, faces) = mesh
    launch!(_mmp_mules_stencil_bounds!, length(cells),
        cells, cell_faces, faces, alpha_prev, alphaMaxLocal, alphaMinLocal)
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

# a boundary cell adds the low-order flux of its boundary faces, and the anti-diffusive flux of its periodic faces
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

# a periodic face widens its cell's bounds with the cell across
@kernel inbounds=true function _mmp_mules_periodic_bounds!(faces, IDs_range, face_map, alpha_prev, alphaMaxLocal, alphaMinLocal)
    i = @index(Global)
    cID = faces.ownerCells[IDs_range[i]][1]
    a = alpha_prev[faces.ownerCells[face_map[i]][1]]
    atomic_max!(alphaMaxLocal.values, cID, min(one(a), a))
    atomic_min!(alphaMinLocal.values, cID, max(zero(a), a))
end

@kernel inbounds=true function _mmp_mules_ratios!(cells, Pplus, Pminus, alpha_star,
    alphaMaxLocal, alphaMinLocal, Rplus, Rminus, dt)
    i = @index(Global)
    TF = eltype(Pplus.values)
    volume = cells.volume[i]

    Pp = Pplus[i]; Pm = Pminus[i]
    Qp = max(zero(TF), (alphaMaxLocal[i] - alpha_star[i])) * volume / dt
    Qm = max(zero(TF), (alpha_star[i] - alphaMinLocal[i])) * volume / dt

    Rplus[i]  = Pp > eps(TF) ? clamp(Qp / Pp, zero(TF), one(TF)) : one(TF)
    Rminus[i] = Pm > eps(TF) ? clamp(Qm / Pm, zero(TF), one(TF)) : one(TF)
end

# boundary faces (c1 = c2) unlimited: only periodic pairs carry anti-diffusive flux there
@inline function _mules_limited(fID, c1, c2, delta, faces, phiAf, Rplus, Rminus)
    fA = phiAf[fID]
    c1 == c2 && return fA
    fA * (fA > 0 ? min(Rplus[c2], Rminus[c1]) : min(Rplus[c1], Rminus[c2]))
end


"""
    compression_flux!(phirf, ∇alphaf, mdotf, C_alpha, config)

Anti-diffusive compression face flux:

    phir_f · Sf = min(Cα · |phi_f|/|Sf|, Phi_max) · (nnhatf · Sf)
"""
function compression_flux!(phirf, ∇alphaf, mdotf, C_alpha, config)
    mesh  = phirf.mesh
    faces = mesh.faces
    TF = value_type(mesh)

    # Phi max limits compression flux for numerical stability, compute it separately:
    phi_over_S_buf = similar(mdotf.values)
    launch!(_fill_phi_over_S!, length(faces), phi_over_S_buf, mdotf, faces)
    phimax = maximum(phi_over_S_buf)

    face_term!(phirf, _compression_flux, config.boundaries.alpha, ∇alphaf, mdotf, TF(C_alpha), TF(phimax))
end

@kernel inbounds=true function _fill_phi_over_S!(buf, mdotf, faces)
    i = @index(Global)
    TF = eltype(buf)
    area = faces[i].area
    buf[i] = abs(mdotf[i]) / (area + eps(TF))
end

@inline function _compression_flux(fID, c1, c2, delta, faces, ∇alphaf, mdotf, C_alpha, phimax)
    area, normal = faces.area[fID], faces.normal[fID]
    TF = typeof(area)
    grad_alpha     = ∇alphaf[fID]
    grad_alpha_mag = norm(grad_alpha)
    nhat = grad_alpha_mag > TF(1.0e-8) / delta ? grad_alpha / grad_alpha_mag : zero(grad_alpha)
    compr_speed = min(C_alpha * (abs(mdotf[fID]) / (area + eps(TF))), phimax)
    compr_speed * (nhat ⋅ (area * normal))
end

"""
    cell_grad_magnitude!(mag_field, grad, config)

Cell-centred `|∇alpha|` from a gradient field, used as the |∇alpha|-weighted face
interpolation weight for kappa_f so that near wall cells with small |∇alpha| don't
ruin the surface-tension force.
"""
function cell_grad_magnitude!(mag_field, grad, config)
    mesh = mag_field.mesh
    launch!(_cell_grad_magnitude!, length(mesh.cells), mag_field, grad.result)
end

@kernel inbounds=true function _cell_grad_magnitude!(mag_field, grad_result)
    i = @index(Global)
    mag_field.values[i] = norm(grad_result[i])
end

"""
    interpolate_weighted!(phif, phi, weight_field, config)

Weighted face interpolation: `phif[f] = (phi_c1·w_c1 + phi_c2·w_c2) /
(w_c1 + w_c2)`. With `w = |∇alpha|` it preserves kappa_f at interfaces and zeros
it in bulk where kappa is noisy.
"""
function interpolate_weighted!(phif::FaceScalarField, phi::ScalarField,
                                 weight_field::ScalarField, config)
    face_term!(phif, _weighted_value, config.boundaries.alpha, phi, weight_field; partner=identity)
end

@inline function _weighted_value(fID, c1, c2, delta, faces, phi, w)
    w1 = w.values[c1]
    w2 = w.values[c2]
    denom = w1 + w2 + eps(eltype(w.values))
    (phi.values[c1] * w1 + phi.values[c2] * w2) / denom
end

"""
    nhat_prep!(nhatf_prep, alpha, ∇alphaf, config)

Builds a face-normal unit vector field from the face-interpolated alpha grad.
"""
nhat_prep!(nhatf_prep, alpha, ∇alphaf, config) =
    face_term!(nhatf_prep, _nhat, config.boundaries.alpha, ∇alphaf; partner=identity)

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

"""
    surface_tension_flux!(rDf, sigma, kappaf, alpha, phi_gf, config)

CSF surface-tension contribution to the face flux:
`phi_gf -= σ · κf · (∇αf · Sf) · rDf`.
"""
surface_tension_flux!(rDf, sigma, kappaf, alpha, phi_gf, config) =
    face_term!(phi_gf, _surface_tension_flux, config.boundaries.p_rgh, phi_gf, rDf, sigma, kappaf, alpha)

# reads only its own face of phi_gf, whose periodic pairs already hold opposite values
@inline function _surface_tension_flux(fID, c1, c2, delta, faces, phi_gf, rDf, sigma, kappaf, alpha)
    normal = faces.normal[fID]
    ∇alphaf_vec = normal * ((alpha[c2] - alpha[c1]) / delta)
    phi_gf[fID] - sigma * kappaf[fID] * (∇alphaf_vec ⋅ (faces.area[fID] * normal)) * rDf[fID]
end

"""
    well_balanced_pressure_grad!(grad_field, face_buf, p_rgh, rho, ghf,
                                  mesh, moments, config; sigma=0, kappaf=nothing,
                                  alpha=nothing)

Overrides `grad_field.values` with a face-snGrad reconstruction of the predictor body force terms:

    face_buf[f] = area_f · ( snGrad(p_rgh) + ghf · snGrad(rho) - sigma·kappaf · snGrad(alpha) )

*Important for stability.
"""
function well_balanced_pressure_grad!(
    grad_field, face_buf, p_rgh, rho, ghf, mesh, moments, config;
    sigma=zero(eltype(p_rgh.values)),
    kappaf, alpha,
)
    face_term!(face_buf, _well_balanced_pressure_face, config.boundaries.p_rgh,
        p_rgh, rho, alpha, ghf, kappaf, sigma)
    reconstruct!(grad_field, face_buf, moments, config)
end

@inline function _well_balanced_pressure_face(fID, c1, c2, delta, faces, p_rgh, rho, alpha, ghf, kappaf, sigma)
    snGrad_p   = (p_rgh[c2] - p_rgh[c1]) / delta
    snGrad_rho = (rho[c2]   - rho[c1])   / delta
    snGrad_a   = (alpha[c2] - alpha[c1]) / delta
    faces.area[fID] * (snGrad_p + ghf[fID] * snGrad_rho - sigma * kappaf[fID] * snGrad_a)
end


function compute_DUmDt!(DUmDt, U, U_prev, gradU, dt, config)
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

function compute_Ur!(Ur, alpha, rho, g, DUmDt, rho1, rho2, mu1, d, tau_d, config)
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

turbulent_dispersion!(Ur, alpha, ∇alpha, turbulence::Laminar, Sc_t, config) = nothing

function turbulent_dispersion!(Ur, alpha, ∇alpha, turbulence, Sc_t, config)

    if !hasproperty(turbulence, :nut)
        return nothing
    end

    nut = turbulence.nut
    launch!(_turbulent_dispersion!, length(Ur), Ur, alpha, ∇alpha.result, nut, Sc_t)
end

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

function face_dot_Sf!(phidotf, phif, config)
    mesh  = phidotf.mesh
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

function div_slip_outer!(vector::VectorField, alphaf, rhof, rho1f, rho2f, Urf, config)
    mesh = vector.mesh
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

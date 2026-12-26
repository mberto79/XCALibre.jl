export FilmPISO

# film thickness and velocity of an EFM flow, coupled by `inner_loops` correctors per step
@kwdef struct FilmPISO <: AbstractAlgorithm
    inner_loops::Int = 2
end

built_on(::Type{<:FilmPISO}) = :flow
accepts(::Type{<:FilmPISO}, flow) = flow isa EFM
default_algorithm(::EFM, ::Transient) = FilmPISO()
# each pass copies h to its old level and sets the time step
max_outer_loops(::Type{<:FilmPISO}) = 1
slots(::Type{<:FilmPISO}) = (AfterFlow(),)
# the wetting field is written after the film's fields
output_fields(solver::Bound{<:FilmPISO}, fields) = [fields; :w => solver.w]

function setup(::FilmPISO, state)
    (; model, config) = state
    (; solvers, schemes, boundaries) = config
    (; U, h, Uf, hf) = model.flow
    coeffs = params(model.flow)
    (; rho, nu) = model.material
    mesh = model.domain
    TF = value_type(mesh)
    any(bc -> bc isa Neumann, boundaries.h) && throw(ArgumentError("Neumann h BC is not implemented for the film " *
        "solver; use Dirichlet, Extrapolated, Zerogradient, Wall, or Symmetry."))

    phif_U = FaceScalarField(mesh)
    filmVelocityFlux = FaceScalarField(mesh)
    nu_h = ScalarField(mesh)
    Sm = ScalarField(mesh)
    surfaceFluxDiv = ScalarField(mesh)
    initialise!(Sm, 0)
    h∇PL = VectorField(mesh)
    Ph = VectorField(mesh)
    τθw = VectorField(mesh)
    Df = FaceScalarField(mesh)

    h_divergence = schemes.h.divergence isa Linear ? LUST() : schemes.h.divergence
    if schemes.h.divergence isa Linear
        @info "Using LUST for film h convection; pure Linear h convection is not checkerboard-safe for this solver"
    end
    isempty(requires(h_divergence)) || throw(ArgumentError("$(typeof(h_divergence)) is not supported for film h convection: " *
        "the conservative film flux is rebuilt from the face weights, without a cell gradient; use Upwind, Linear, LUST or LUSTDC"))
    if bounded(h_divergence)
        error("$(typeof(h_divergence)) is not supported for film h convection because the final conservative film flux cannot yet be reconstructed consistently for that scheme.")
    end

    U_eqn = Equation(Time(h, U) + Divergence(phif_U, U) + Si(nu_h, U) == Source(Ph) + Source(τθw);
        name=:U, region=state.region, bcs=boundaries.U, schemes=schemes.U, solver=solvers.U)
    # h convection stays without the gradient: film_flux! rebuilds the conservative flux from the face weights
    h_eqn = Equation(Time(h) + Divergence(h_divergence, filmVelocityFlux, h) - Laplacian(Df, h) == -Source(surfaceFluxDiv) + Source(Sm);
        name=:h, region=state.region, bcs=boundaries.h, schemes=schemes.h, solver=solvers.h, relaxation=Explicit())

    capillaryDtFaces = FaceScalarField(mesh)
    phif = FaceScalarField(mesh)
    # Parabolic velocity profile correction (Meredith Eq 2 Dv): ∫u² dy = (6/5) h ū²
    profile_factor = TF(6) / TF(5)

    mdotf = model.flow.mdotf # the region's face flux: InletOutlet reads its sign
    filmSurfaceFlux = FaceScalarField(mesh)
    divSurfaceFlux = Div(filmSurfaceFlux; mesh, result=surfaceFluxDiv)
    PLf = FaceScalarField(mesh)
    ∇PL = Grad(PLf; region=state.region, bcs=Prefilled(), buffer=PLf)
    P_hydrf = FaceScalarField(mesh)
    P_surf = ScalarField(mesh)
    P_surff = FaceScalarField(mesh)
    ∇P_hydr = Grad(P_hydrf; region=state.region, bcs=Prefilled(), buffer=P_hydrf)
    ∇P_surf = Grad(P_surff; region=state.region, bcs=Prefilled(), buffer=P_surff)

    tempU = VectorField(mesh)
    Δhf = FaceScalarField(mesh)
    Δh = Div(FaceVectorField(mesh); mesh) # the surface Laplacian of h, from its face gradient

    w = ScalarField(mesh)
    wf = FaceScalarField(mesh)
    wcf = FaceScalarField(mesh)

    Hv = VectorField(mesh)
    rD = ScalarField(mesh)
    rDf = FaceScalarField(mesh)
    surfaceNormal = VectorField(mesh)
    gravityTangent = VectorField(mesh)
    gNormalf = FaceScalarField(mesh)

    on_geometry!(state.region, () -> film_geometry!(mesh, surfaceNormal, gravityTangent, gNormalf, coeffs.gravity))

    mesh_boundaries = get_boundaries(mesh.boundaries)
    wetting_BCs = [
        hBC isa AbstractDirichlet ? Dirichlet(boundary.name, 1) : connects(hBC) ? hBC : Zerogradient(boundary.name)
        for (hBC, boundary) in zip(boundaries.h, mesh_boundaries)
    ]
    internal_BCs = (w = Tuple(bind_patches(wetting_BCs, mesh)),)
    ∇w = Grad(w; region=state.region, scheme=schemes.h.gradient, bcs=internal_BCs.w, buffer=wf)
    wetting_mode = coeffs.wetting_mode

    # the time-step limits read the initial film state
    time = state.region.clock.time
    nonnegative!(h)
    update_wetting_fields!(mesh, w, wf, h, internal_BCs.w, coeffs.h_crit, wetting_mode, time)
    capillary_wetting!(mesh, wcf, w, wf)
    Pg = zero(TF) # Test Pg term set to zero, as the gradient is found this value doesn't matter
    update_film_pressure_fields!(mesh, Δh, hf, Δhf, P_hydrf, P_surf, P_surff, h,
        boundaries.h, rho.values[1], coeffs.sigma, gNormalf, time)
    update_film_fluxes!(mesh, phif, filmVelocityFlux, mdotf, Uf, U, hf, w, wf,
        boundaries.U, boundaries.h, time, phif_U, profile_factor)
    # the end of a step computes them for the next (start! only for the first)
    foreach(((n, f),) -> restart_data!(state.region, n, f; oriented=true), (:mdotf => mdotf, :phif_U => phif_U))
    foreach(((n, f),) -> restart_data!(state.region, n, f),
        (:nu_h => nu_h, :Ph => Ph, :h∇PL => h∇PL, :P_surf => P_surf, :P_surff => P_surff, :w => w, :wf => wf, :wcf => wcf, :τθw => τθw))

    (; model, config, U, h, Uf, hf, coeffs, rho, nu, U_eqn, h_eqn, phif_U, nu_h, h∇PL, Ph, τθw,
        filmVelocityFlux, Df, surfaceFluxDiv, phif, profile_factor, mdotf, filmSurfaceFlux,
        divSurfaceFlux, PLf, ∇PL, P_hydrf, P_surf, P_surff, ∇P_hydr, ∇P_surf, tempU, Δh, Δhf,
        w, wf, wcf, Hv, rD, rDf, surfaceNormal, gravityTangent, gNormalf, internal_BCs, ∇w,
        wetting_mode, Pg, capillaryDtFaces)
end
courant_criteria(s::Bound{<:FilmPISO}) = (ConvectiveCo(), FilmCo(s.phif, s.hf, s.coeffs.h_crit))
time_step_limits(s::Bound{<:FilmPISO}) = (CapillaryLimit(s.capillaryDtFaces, s.hf, s.wf, s.rho.values[1], s.coeffs),)

function start!(solver::Bound{<:FilmPISO})
    (; nu_h, nu, h, coeffs, PLf, P_hydrf, P_surff, Pg, ∇PL, ∇w, Ph, h∇PL, τθw,
        gravityTangent, rho) = solver
    @. nu_h = 3*nu/max(h, coeffs.h_floor)
    @. PLf = Pg - P_hydrf - P_surff
    grad!(∇PL)
    grad!(∇w)
    film_forces!(Ph, h∇PL, τθw, h, ∇PL, ∇w, gravityTangent, coeffs, rho.values[1])
end

function iterate!(solver::Bound{<:FilmPISO})
    (; model, config, U, h, Uf, hf, coeffs, rho, nu, U_eqn, h_eqn, phif_U, nu_h, h∇PL, Ph, τθw,
        filmVelocityFlux, Df, phif, profile_factor, mdotf, filmSurfaceFlux,
        divSurfaceFlux, PLf, ∇PL, P_hydrf, P_surf, P_surff, ∇P_hydr, ∇P_surf, tempU, Δh, Δhf,
        w, wf, wcf, Hv, rD, rDf, surfaceNormal, gravityTangent, gNormalf, internal_BCs, ∇w,
        wetting_mode, Pg) = solver
    (; inner_loops) = solver.params
    mesh = model.domain
    (; boundaries) = config
    clock = solver.region.clock
    time = clock.time
    ρ = rho.values[1]

    solve!(U_eqn, -Source(h∇PL)) # H/a_P without the pressure force: the correctors add it
    @. U = tangential(U, surfaceNormal)

    face_coefficient!(rDf, rD, U_eqn, boundaries.U)

    for i ∈ 1:inner_loops
        # PISO corrector: H is built from the velocity corrected in the previous loop
        # (the predictor in the first loop), so that a converged step satisfies the
        # discrete momentum equation independently of Δt.
        H!(Hv, U_eqn)

        @. tempU = tangential(Hv, surfaceNormal)
        update_film_fluxes!(mesh, phif, filmVelocityFlux, mdotf, Uf, tempU, hf, w, wf,
            boundaries.U, boundaries.h, time, phif_U, profile_factor
        )

        film_diffusivity!(Df, rDf, hf, wcf, gNormalf, boundaries.U, mesh)
        update_film_surface_flux!(mesh, filmSurfaceFlux, rDf, hf, wf, w, filmVelocityFlux, boundaries.h,
            P_surf, P_surff, ρ
        )
        zero_film_correction_flux!(filmSurfaceFlux, boundaries.U, mesh)
        div!(divSurfaceFlux)

        solve!(h_eqn)
        relax!(h_eqn; final=i == inner_loops)

        nonnegative!(h)
        update_wetting_fields!(mesh, w, wf, h, internal_BCs.w, coeffs.h_crit, wetting_mode, time)
        capillary_wetting!(mesh, wcf, w, wf)

        update_film_pressure_fields!(mesh, Δh, hf, Δhf, P_hydrf, P_surf, P_surff, h,
            boundaries.h, ρ, coeffs.sigma, gNormalf, time
        )
        film_diffusivity!(Df, rDf, hf, wcf, gNormalf, boundaries.U, mesh)

        correct_film_velocity!(U, Hv, h, ∇P_hydr, ∇P_surf, rD, ρ, surfaceNormal)
        @. tempU = tangential(Hv, surfaceNormal)
        update_film_fluxes!(mesh, phif, filmVelocityFlux, mdotf, Uf, tempU, hf, w, wf,
            boundaries.U, boundaries.h, time, phif_U, profile_factor
        )
        update_film_surface_flux!(mesh, filmSurfaceFlux, rDf, hf, wf, w, filmVelocityFlux, boundaries.h,
            P_surf, P_surff, ρ
        )
        zero_film_correction_flux!(filmSurfaceFlux, boundaries.U, mesh)
        film_flux!(mesh, phif, filmSurfaceFlux, Df, h_eqn, hf, w, wf, boundaries.h)
    end

    @. nu_h = 3*nu/max(h, coeffs.h_floor)
    @. PLf = Pg - P_hydrf - P_surff

    grad!(∇PL)

    update_wetting_fields!(mesh, w, wf, h, internal_BCs.w, coeffs.h_crit, wetting_mode, time)
    capillary_wetting!(mesh, wcf, w, wf)

    @. U = U*w

    # Momentum is convected by the final conservative film flux (the h-equation flux
    # of the last inner loop), not by a flux rebuilt from H/a_P.
    @. phif_U = profile_factor*phif

    grad!(∇w)
    film_forces!(Ph, h∇PL, τθw, h, ∇PL, ∇w, gravityTangent, coeffs, ρ)

    update_models!(solver, AfterFlow())
    nothing
end

# NEW SECTION: film geometry and fields

# the normal n turned against gravity G
@inline against(G, n) = G ⋅ n > zero(n[1]) ? -n : n

# cell normals and gravity tangents, and G·n_f at the faces, all normals against gravity
function film_geometry!(mesh, surfaceNormal, gravityTangent, gNormalf, G)
    cell_normals!(surfaceNormal, mesh)
    foreach_cell(surfaceNormal) do i
        n = against(G, surfaceNormal[i])
        t = tangential(G, n)
        surfaceNormal[i] = n
        gravityTangent[i] = sqrt(t ⋅ t) <= eps(one(t[1])) ? zero(G) : t
    end
    face_term!(mesh, gNormalf, gravity_normal, surfaceNormal, G; partner=identity)
end

# G·n_f, n_f the mean normal of the face's cells (the owner's on a boundary face)
@inline function gravity_normal(face, n, G)
    nf = n[face.P]
    if joins_cells(face)
        n2 = n[face.N]
        nf += ifelse(nf ⋅ n2 < zero(nf[1]), -n2, n2)
        m = sqrt(nf ⋅ nf)
        m > eps(m) && (nf /= m)
    end
    G ⋅ against(G, nf)
end

function update_film_pressure_fields!(mesh, Δh, hf, Δhf, P_hydrf, P_surf, P_surff, h, hBCs, rho, σ, gNormalf, time)
    surface_gradient!(mesh, Δh.flux, hf, h, hBCs, time)
    div!(Δh)
    interpolate!(mesh, Δhf, Δh) # gives Δh its ghosts, which ∇P_surf then reads through P_surf
    @. P_surf = σ*Δh
    foreach_face(hf) do f
        P_hydrf[f] = rho*hf[f]*gNormalf[f]
        P_surff[f] = σ*Δhf[f]
    end
end

function update_film_fluxes!(mesh, phif, filmVelocityFlux, mdotf, Uf, U, hf, w, wf, UBCs, hBCs, time, scaledFlux, scale)
    interpolate!(mesh, Uf, U)
    correct_boundaries!(mesh, Uf, U, UBCs, time)
    flux!(mesh, mdotf, Uf)
    map_patches!((bc, F, f) -> admitted_flux(bc, F), mdotf, hBCs, mesh)
    wetted_flux!(mesh, filmVelocityFlux, mdotf, w, wf)
    foreach_face(phif) do f
        F = filmVelocityFlux[f]*hf[f]
        phif[f] = F
        scaledFlux[f] = scale*F
    end
end

function film_forces!(Ph, h∇PL, τθw, h, ∇PL, ∇w, gravityTangent, coeffs, rho)
    contact_line_scale = coeffs.beta * coeffs.sigma / rho * (1 - cosd(coeffs.theta_m))
    h_crit = coeffs.h_crit
    foreach_cell(h) do i
        hi = h[i]
        Ph[i] = hi*gravityTangent[i]
        h∇PL[i] = hi*∇PL[i]/rho
        τθw[i] = hi/(hi + h_crit)*contact_line_scale*∇w[i]
    end
end

# the wetted fraction of a cell of film thickness h
@inline wetting(::Val{:allwet}, h, h_crit) = one(h)
@inline wetting(::Val{:smooth}, h, h_crit) = (s = clamp(h/max(h_crit, eps(h_crit)), zero(h), one(h)); s*s*(3 - 2*s))
@inline wetting(mode, h, h_crit) = ifelse(h > h_crit, one(h), zero(h))

function update_wetting_fields!(mesh, w, wf, h, wBCs, h_crit, wetting_mode, time)
    foreach_cell(w) do i
        w[i] = wetting(wetting_mode, h[i], h_crit)
    end
    interpolate!(mesh, wf, w)
    correct_boundaries!(mesh, wf, w, wBCs, time)
    @. wf = clamp(wf, zero(wf), one(wf))
end

# the wetting that carries capillary waves across a face: both cells wetted (the face value on a boundary face)
capillary_wetting!(mesh, wcf, w, wf) =
    face_term!(mesh, wcf, (face, w, wf) -> joins_cells(face) ? min(w[face.P], w[face.N]) : wf[face.id], w, wf; partner=identity)

# the face flux F times the wetting of its donor cell (the face wetting on a boundary face)
wetted_flux!(mesh, dest, F, w, wf) = face_term!(mesh, dest, wetted, F, w, wf)
@inline function wetted(face, F, w, wf)
    f = face.id
    Ff = F[f]
    wetting = joins_cells(face) ? w[ifelse(Ff >= zero(Ff), face.P, face.N)] : wf[f]
    Ff*clamp(wetting, zero(wetting), one(wetting))
end

nonnegative!(h) = @. h = ifelse(h < zero(h), zero(h), h)

# NEW SECTION: film fluxes at the boundaries

# film flux through a boundary: as computed where h is fixed, none through walls and symmetry planes, outflow elsewhere
@inline admitted_flux(::AbstractDirichlet, F) = F
@inline admitted_flux(::Union{Wall,Symmetry}, F) = zero(F)
@inline admitted_flux(bc, F) = max(F, zero(F))

# where h is fixed, a correction flux does not reverse the reference flux and the total flux keeps its sign
@inline limit_correction(::AbstractDirichlet, F, ref) = ifelse(ref < zero(ref), min(F, -ref), ifelse(ref > zero(ref), max(F, -ref), zero(F)))
@inline limit_correction(bc, F, ref) = F
@inline limit_total(::AbstractDirichlet, F, ref) = ifelse(ref < zero(ref), min(F, zero(F)), ifelse(ref > zero(ref), max(F, zero(F)), zero(F)))
@inline limit_total(bc, F, ref) = F

# Where the U BC fixes the normal velocity the film flux is h_b·(U_b·S): the gravity (Df) and surface-tension correction
# fluxes, scaled by rD_f and hence by Δt, are zeroed there so that a prescribed inflow is honoured independently of Δt.
@inline fixes_normal_velocity(::Union{AbstractDirichlet,Wall,RotatingWall,Slip,Symmetry}) = true
@inline fixes_normal_velocity(bc) = false
zero_film_correction_flux!(F, UBCs, mesh) = map_patches!((bc, Ff, f) -> fixes_normal_velocity(bc) ? zero(Ff) : Ff, F, UBCs, mesh)

# the gravity diffusivity -rD_f h_f² w_f (G·n_f)
function film_diffusivity!(Df, rDf, hf, wcf, gNormalf, UBCs, mesh)
    @. Df = -rDf*hf^2*wcf*gNormalf
    zero_film_correction_flux!(Df, UBCs, mesh)
end

# the surface-tension flux rD_f h_f² w_f A ∂P_surf/∂n / ρ, wetted by donor and limited where h is fixed
function update_film_surface_flux!(mesh, filmSurfaceFlux, rDf, hf, wf, w, filmVelocityFlux, hBCs, P_surf, P_surff, rho)
    face_term!(mesh, filmSurfaceFlux, surface_tension_flux, rDf, hf, wf, P_surf, P_surff, rho)
    wetted_flux!(mesh, filmSurfaceFlux, filmSurfaceFlux, w, wf)
    map_patches!((bc, F, f) -> limit_correction(bc, F, filmVelocityFlux[f]), filmSurfaceFlux, hBCs, mesh)
end
@inline surface_tension_flux(face, rDf, hf, wf, P, Pf, rho) =
    (f = face.id; rDf[f]*hf[f]*hf[f]*wf[f]*face.area*two_point_gradient(P, Pf, face)/rho)

# the conservative film flux: convection by the h scheme, surface tension and the gravity diffusion of h (on a boundary
# face the convective flux already in phif, with the gravity diffusion only where h is fixed)
function film_flux!(mesh, phif, filmSurfaceFlux, Df, h_eqn, hf, w, wf, hBCs)
    convection = find_term(Divergence, h_eqn)
    face_term!(mesh, phif, film_face_flux, phif, convection, filmSurfaceFlux, Df, h_eqn.unknown, hf, hBCs)
    wetted_flux!(mesh, phif, phif, w, wf)
    map_patches!((bc, F, f) -> admitted_flux(bc, limit_total(bc, F, convection.flux[f])), phif, hBCs, mesh)
end

@inline function film_face_flux(face, phif, convection, S, Df, h, hf, hBCs)
    f = face.id
    diffusion = Df[f]*face.area*two_point_gradient(h, hf, face)
    if !joins_cells(face)
        fixed = on_patch((bc, i) -> bc isa AbstractDirichlet ? diffusion : zero(diffusion), hBCs, f)
        return phif[f] + S[f] - something(fixed, zero(diffusion))
    end
    convection.flux[f]*convected_value(convection, face) + (S[f] - diffusion)
end

# NEW SECTION: film time-step constraints

# film Courant number ½Σ|φf|/(max(|hf|, h_crit) V)
struct FilmCo{P,H,T} <: FluxCourant
    phif::P
    hf::H
    h_crit::T
end
Adapt.@adapt_structure FilmCo

@inline face_flux(c::FilmCo, fID) = abs(c.phif[fID]) / max(abs(c.hf[fID]), c.h_crit)

# shallow-film capillary bound and the user cap coeffs.capillary_dt, both off when σ = 0
struct CapillaryLimit{F,H,W,R,C} <: TimeStepLimit
    dt_faces::F
    hf::H
    wf::W
    rho::R
    coeffs::C
end

function max_time_step(l::CapillaryLimit, model)
    (; h_crit, capillary_dt) = l.coeffs; σ = l.coeffs.sigma
    TF = eltype(l.dt_faces.values)
    σ > 0 || return TF(Inf)
    face_term!(model.domain, l.dt_faces, capillary_time_step, l.hf, l.wf, l.rho, σ, h_crit; partner=identity)
    dt_wave = minimum(l.dt_faces.values)
    dt_max = isfinite(dt_wave) && dt_wave > 0 ? TF(dt_wave) : TF(Inf)
    return capillary_dt > 0 ? min(dt_max, TF(capillary_dt)) : dt_max
end

# shallow-film capillary CFL from ω² = (σ h / ρ) k⁴, with k = 2π / Δx, on wetted interior faces thicker than h_crit
@inline capillary_time_step(face, hf, wf, rho, σ, h_crit) = (f = face.id; δ = face.delta;
    joins_cells(face) && wf[f] > zero(wf[f]) && hf[f] > h_crit ? sqrt(rho * δ^4 / ((2 * oftype(δ, π))^2 * σ * max(hf[f], h_crit))) :
    oftype(hf[f], Inf))

# U = H/a_P + h rD ∇_s P / ρ on the surface, with the hydrostatic and surface-tension pressures
function correct_film_velocity!(U, Hv, h, ∇P_hydr, ∇P_surf, rD, rho, surfaceNormal)
    grad!(∇P_hydr)
    grad!(∇P_surf)
    gh, gs = ∇P_hydr.result, ∇P_surf.result
    @. U = tangential(Hv + tangential(gh + gs, surfaceNormal)*h*rD/rho, surfaceNormal)
end

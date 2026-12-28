export FilmPISO

"""
    FilmPISO(; inner_loops=2, max_capillary_courant=1.0, h_floor=1e-15)

The thickness and velocity of an `EFM` flow, coupled by `inner_loops` correctors per step. `h` is convected by its scheme, `LUST()` for
`Linear()`, under which it is free to oscillate from cell to cell. The step is at most
`max_capillary_courant` of that in which a capillary wave crosses a cell; `h_floor`: the least thickness (m) the wall friction
divides by.
"""
@kwdef struct FilmPISO{C,L} <: AbstractAlgorithm
    inner_loops::Int = 2
    max_capillary_courant::C = 1.0
    h_floor::L = InSI(1e-15)
end
units(::Type{<:FilmPISO}) = (h_floor=SI.distance,)

built_on(::Type{<:FilmPISO}) = :flow
accepts(::Type{<:FilmPISO}, flow) = flow isa EFM
default_algorithm(::EFM, ::Transient) = FilmPISO()
supports(::Type{<:FilmPISO}, ::SteadyState) = false
closes_pass(::Type{<:FilmPISO}) = true
# the wetting field is written after the film's fields
output_fields(solver::Bound{<:FilmPISO}, fields) = [fields; :w => solver.w]

function setup(algorithm::FilmPISO, state)
    (; model, config, region) = state
    (; schemes, boundaries) = config
    (; U, h, Uf, hf, phif, film_flux, wall_velocity, tau_gas, p_gas) = model.flow
    coeffs, closure = params(model.flow), params(model.turbulence)
    (; rho, nu) = model.material
    mesh = model.domain
    TF = value_type(mesh)
    any(bc -> bc isa Neumann, boundaries.h) && throw(ArgumentError("Neumann h BC is not implemented for the film " *
        "solver; use Dirichlet, Extrapolated, Zerogradient, Wall, or Symmetry."))
    h_divergence = schemes.h.divergence isa Linear ? LUST() : schemes.h.divergence
    isempty(requires(h_divergence)) && !bounded(h_divergence) || throw(ArgumentError("$(typeof(h_divergence)) is not supported for film h " *
        "convection: the conservative film flux is rebuilt from the face weights, without a cell gradient; use Upwind, Linear, LUST or LUSTDC"))

    cells() = ScalarField(mesh)
    faces() = FaceScalarField(mesh)
    vectors() = VectorField(mesh)
    phif_U, filmVelocityFlux, filmSurfaceFlux, Df = (faces() for _ ∈ 1:4)
    friction, Sm = cells(), cells()
    h∇PL, Ph, τθw = vectors(), vectors(), vectors()
    U_eqn = Equation(Time(h, U) + Divergence(phif_U, U) + Si(friction, U) == Source(Ph) + Source(τθw); region)
    divSurfaceFlux = Div(filmSurfaceFlux; mesh)
    # h convection stays without the gradient: film_flux! rebuilds the conservative flux from the face weights
    h_eqn = Equation(Time(h) + Divergence(h_divergence, filmVelocityFlux, h) - Laplacian(Df, h) == -Source(divSurfaceFlux.result) + Source(Sm);
        region, relaxation=FieldRelaxation(), bounds=(zero(TF), typemax(TF)))
    m = Elimination(U_eqn; region, memory=NoFluxMemory())

    given(f) = Grad(f; region, bcs=Prefilled(), buffer=f)
    PLf, P_hydrf, P_surf, w, U_star = faces(), faces(), cells(), cells(), vectors()
    P_surface = FaceView(P_surf; region)
    ∇PL, ∇P_hydr, ∇P_surf = given(PLf), given(P_hydrf), given(P_surface.result)
    ∇p_gas = Grad(p_gas; region, scheme=LeastSquares(), bcs=CellsOnly()) # exact for the uniform pressure of a gas on a curved surface
    Uface, U_starface = (FaceView(u; region, bcs=boundaries.U, buffer=Uf) for u ∈ (U, U_star))
    hface = FaceView(h; region, bcs=boundaries.h, buffer=hf)
    Δh = Div(NormalGradient(hface); mesh)

    wetting_bcs = Tuple(bind_patches([bc isa AbstractDirichlet ? Dirichlet(b.name, 1) : connects(bc) ? bc : Zerogradient(b.name)
        for (bc, b) ∈ zip(boundaries.h, get_boundaries(mesh.boundaries))], mesh))
    wface = FaceView(w; region, bcs=wetting_bcs)
    ∇w = Grad(w; region, scheme=schemes.h.gradient, bcs=wetting_bcs, buffer=wface.result)
    wcf, capillaryDtFaces = faces(), faces()

    surfaceNormal, gravityTangent, gNormalf, wall_face_velocity = vectors(), vectors(), faces(), FaceVectorField(mesh)
    on_geometry!(region, () -> begin
        film_geometry!(mesh, surfaceNormal, gravityTangent, gNormalf, checked_gravity(mesh, coeffs.gravity))
        wall_velocity!(wall_velocity, coeffs.wall_motion, mesh.cell_centre)
        wall_velocity!(wall_face_velocity, coeffs.wall_motion, mesh.faces.centre)
    end)

    # the end of a step computes them for the next (start! only for the first)
    foreach(((n, f),) -> restart_data!(region, n, f; oriented=true), (:phif => phif, :phif_U => phif_U, :film_flux => film_flux))
    foreach(((n, f),) -> restart_data!(region, n, f),
        (:P_surf => P_surf, :P_surff => P_surface.result, :w => w, :wf => wface.result, :wcf => wcf,
        :hf => hf, :P_hydrf => P_hydrf, :tau_gas => tau_gas, :p_gas => p_gas))

    film = (; model, config, region, U, h, hf, coeffs, closure, rho=rho[1], nu=nu[1], U_eqn, h_eqn, phif, phif_U, film_flux, filmVelocityFlux,
        filmSurfaceFlux, divSurfaceFlux, Df, friction, Ph, h∇PL, τθw, tau_gas, p_gas, ∇p_gas, PLf, ∇PL, P_hydrf, ∇P_hydr, P_surface, ∇P_surf, U_star, Uface, U_starface,
        hface, Δh, w, wf=wface.result, wcf, wface, ∇w, m, surfaceNormal, gravityTangent, gNormalf, wall_velocity, wall_face_velocity, capillaryDtFaces,
        h_floor=TF(algorithm.h_floor))
    film_state!(film) # the limits of the first time step read it
    Base.structdiff(film, (; film.region))
end
# the wetting, pressures and fluxes of the thickness and velocity
film_state!(film) = (thickness_state!(film); volume_flux!(film, film.Uface); convecting_flux!(film))

# the wetting and the pressures of the thickness: hydrostatic, and that of surface tension, σ ∇²h
function thickness_state!((; model, h, coeffs, rho, P_hydrf, P_surface, hface, Δh, w, wf, wcf, wface, gNormalf))
    mesh = model.domain
    @. w = wetting($(Ref(coeffs.wetting_mode)), h, coeffs.h_crit)
    interpolate!(wface)
    @. wf = clamp(wf, 0, 1)
    capillary_wetting!(mesh, wcf, w, wf)
    interpolate!(hface)
    div!(Δh)
    P_surf = P_surface.field
    @. P_surf = coeffs.sigma*Δh
    exchange!(mesh, P_surf)
    interpolate!(P_surface)
    @. P_hydrf = rho*hface*gNormalf
end

# the flux h_f u⋅S of the film moving at the velocity `uf` views, by its volume flux u⋅S
function volume_flux!(solver, uf)
    (; model, config, hf, filmVelocityFlux, film_flux, phif, w, wf) = solver
    mesh = model.domain
    interpolate!(uf)
    flux!(mesh, phif, uf.result)
    map_patches!((bc, F, f) -> admitted_flux(bc, F), phif, config.boundaries.h, mesh)
    wetted_flux!(mesh, filmVelocityFlux, phif, w, wf)
    @. film_flux = filmVelocityFlux*hf
end
# the flux of the film as it carries momentum
function convecting_flux!((; phif_U, closure, Uface, wall_face_velocity, hf, h_floor, nu, film_flux))
    interpolate!(Uface)
    phif_U .= momentum_factor.(Ref(closure), Uface, wall_face_velocity, max.(hf, h_floor), nu).*film_flux
end

# the flux of H/a_P along the surface
function predicted_flux!(solver)
    @. solver.U_star = tangential(solver.m.H, solver.surfaceNormal)
    volume_flux!(solver, solver.U_starface)
end

courant_criteria(s::Bound{<:FilmPISO}) = (ConvectiveCo(), FilmCo(s.film_flux, s.hf, s.coeffs.h_crit))
time_step_limits(s::Bound{<:FilmPISO}) = (CapillaryLimit(s.capillaryDtFaces, s.hf, s.wf, s.rho, s.coeffs, s.params.max_capillary_courant),)

start!(solver::Bound{<:FilmPISO}) = film_state!(solver)

function iterate!(solver::Bound{<:FilmPISO})
    (; U, h, U_eqn, h_eqn, h∇PL, divSurfaceFlux, ∇P_hydr, ∇P_surf, w, m, surfaceNormal, rho) = solver
    (; inner_loops) = solver.params

    film_forces!(solver)
    solve!(U_eqn, -Source(h∇PL)) # H/a_P without the pressure force: the correctors add it
    @. U = tangential(U, surfaceNormal)
    eliminate!(m)

    for i ∈ 1:inner_loops
        H!(m.H, U_eqn) # of the velocity corrected in the previous loop: a converged step does not depend on Δt
        predicted_flux!(solver)
        film_surface_flux!(solver)
        div!(divSurfaceFlux)
        solve!(h_eqn)
        relax!(h_eqn; final=last_pass(solver) && i == inner_loops)

        thickness_state!(solver)
        # U = H/a_P + h rD ∇_s P/ρ, with the hydrostatic and surface-tension pressures
        grad!(∇P_hydr)
        grad!(∇P_surf)
        @. U = tangential(m.H + tangential(∇P_hydr + ∇P_surf, surfaceNormal)*h*m.r/rho, surfaceNormal)
        predicted_flux!(solver)
        film_surface_flux!(solver)
        film_flux!(solver)
    end

    @. U = U*w
    convecting_flux!(solver) # momentum is convected by the conservative flux of the thickness equation
end

# NEW SECTION: the forces of the film

# those of the momentum solve: the friction of the wall, gravity, what the gas does, the pressures and the contact line
function film_forces!((; model, h, U, friction, closure, nu, rho, h_floor, coeffs, PLf, ∇PL, P_hydrf, P_surface, ∇w, ∇p_gas, Ph, h∇PL, τθw,
        tau_gas, gravityTangent, surfaceNormal, wall_velocity, p_gas))
    c = Ref(closure)
    exchange!(model.domain, p_gas) # an interface sets the cells of this rank
    @. friction = wall_friction($c, norm(U - wall_velocity), max(h, h_floor), nu)
    @. PLf = -P_hydrf - P_surface
    foreach(grad!, (∇PL, ∇w, ∇p_gas))
    # the shear of the gas acts on the surface and, by the profile it gives the film, on the wall
    @. Ph = h*(gravityTangent - tangential(∇p_gas, surfaceNormal)/rho) + friction*wall_velocity +
        (1 + wall_share($c, norm(U - wall_velocity), max(h, h_floor), nu))*tau_gas/rho
    @. h∇PL = h*∇PL/rho
    line = coeffs.beta*coeffs.sigma/rho*(1 - cosd(coeffs.theta_m))
    @. τθw = h/(h + coeffs.h_crit)*line*∇w
end

# NEW SECTION: film geometry and fields

# the normals out of the film, gravity along the surface, and G·n_f at the faces, n_f the mean normal of the face's cells
function film_geometry!(mesh, surfaceNormal, gravityTangent, gNormalf, G)
    film_normals!(surfaceNormal, mesh, G)
    @. gravityTangent = tangential($(Ref(G)), surfaceNormal)
    face_term!(mesh, gNormalf, (face, n, G) -> G ⋅ normalize(joins_cells(face) ? n[face.P] + n[face.N] : n[face.P]), surfaceNormal, G; partner=identity)
end
# those of a mesh in the x-y plane against gravity, on either side of it
film_normals!(n, mesh, G) = (cell_normals!(n, mesh); isnothing(mesh.cell_normal) && (n .= against.(Ref(G), n)); n)
@inline against(G, n) = G ⋅ n > zero(n[1]) ? -n : n

# the velocity of the wall under the film at the points `x`
wall_velocity!(U, ::Nothing, x) = nothing # at rest
wall_velocity!(U, velocity, x) = U .= Ref(SVector{3,value_type(U)}(velocity))
wall_velocity!(U, motion::RigidRotation, x) = U .= ModelPhysics.Frame(motion, value_type(U)).(x)

# the wetted fraction of a cell of film thickness h
@inline wetting(::Val{:allwet}, h, h_crit) = one(h)
@inline wetting(::Val{:smooth}, h, h_crit) = (s = clamp(h/max(h_crit, eps(h_crit)), zero(h), one(h)); s*s*(3 - 2*s))
@inline wetting(mode, h, h_crit) = ifelse(h > h_crit, one(h), zero(h))

# the wetting that carries capillary waves across a face: both cells wetted (the face value on a boundary face)
capillary_wetting!(mesh, wcf, w, wf) =
    face_term!(mesh, wcf, (face, w, wf) -> joins_cells(face) ? min(w[face.P], w[face.N]) : wf[face.id], w, wf; partner=identity)

# the face flux F times the wetting of its donor cell (the face wetting on a boundary face)
wetted_flux!(mesh, dest, F, w, wf) = face_term!(mesh, dest, wetted, F, w, wf)
@inline function wetted(face, F, w, wf)
    f = face.id
    Ff = F[f]
    wetting = joins_cells(face) ? ifelse(Ff >= zero(Ff), w[face.P], w[face.N]) : wf[f]
    Ff*clamp(wetting, zero(wetting), one(wetting))
end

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

# Where the U BC fixes the velocity the film flux is h_b·(U_b·S): the gravity (Df) and surface-tension correction
# fluxes, scaled by rD_f and hence by Δt, are zeroed there so that a prescribed inflow is honoured independently of Δt.
zero_film_correction_flux!(F, UBCs, mesh) = map_patches!((bc, Ff, f) -> fixes_value(bc) ? zero(Ff) : Ff, F, UBCs, mesh)

# the gravity diffusivity -r_f h_f² w_f (G·n_f), negative where the film hangs from its wall
function film_diffusivity!((; Df, m, hf, wcf, gNormalf, model, config))
    @. Df = -m.rf*hf^2*wcf*gNormalf
    zero_film_correction_flux!(Df, config.boundaries.U, model.domain)
end

# the explicit fluxes along the surface: that of surface tension, r_f h_f² w_f A ∂P_surf/∂n / ρ, wetted by donor and limited where h is
# fixed, and the gravity of a hanging film, whose negative diffusivity is no part of a matrix
function film_surface_flux!(solver)
    (; filmSurfaceFlux, m, hf, w, wf, filmVelocityFlux, P_surface, hface, Df, rho, model, config) = solver
    mesh, (; U, h) = model.domain, config.boundaries
    film_diffusivity!(solver)
    F, ∂P∂n, ∂h∂n = filmSurfaceFlux, NormalGradient(P_surface), NormalGradient(hface)
    @. F = m.rf*hf^2*wf*∂P∂n/rho - min(Df, 0)*∂h∂n
    @. Df = max(Df, 0)
    wetted_flux!(mesh, F, F, w, wf)
    map_patches!((bc, F, f) -> limit_correction(bc, F, filmVelocityFlux[f]), F, h, mesh)
    zero_film_correction_flux!(F, U, mesh)
end

# the conservative film flux: the explicit part, and the convection and gravity diffusion of the h equation
function film_flux!((; film_flux, filmSurfaceFlux, h_eqn, w, wf, model, config))
    mesh = model.domain
    @. film_flux = filmSurfaceFlux
    add_flux!(film_flux, h_eqn)
    wetted_flux!(mesh, film_flux, film_flux, w, wf)
    volume_flux = find_term(Divergence, h_eqn).flux
    map_patches!((bc, F, f) -> admitted_flux(bc, limit_total(bc, F, volume_flux[f])), film_flux, config.boundaries.h, mesh)
end

# NEW SECTION: film time-step constraints

# film Courant number ½Σ|φf|/(max(|hf|, h_crit) V)
struct FilmCo{P,H,T} <: FluxCourant
    film_flux::P
    hf::H
    h_crit::T
end
Adapt.@adapt_structure FilmCo

@inline face_flux(c::FilmCo, fID) = abs(c.film_flux[fID]) / max(abs(c.hf[fID]), c.h_crit)

# shallow-film capillary bound, off when σ = 0
struct CapillaryLimit{F,H,W,R,C,T} <: TimeStepLimit
    dt_faces::F
    hf::H
    wf::W
    rho::R
    coeffs::C
    max_courant::T
end

function max_time_step(l::CapillaryLimit, model)
    (; h_crit, sigma) = l.coeffs
    TF = eltype(l.dt_faces.values)
    sigma > 0 || return TF(Inf)
    face_term!(model.domain, l.dt_faces, capillary_time_step, l.hf, l.wf, l.rho, sigma, h_crit; partner=identity)
    dt_wave = minimum(l.dt_faces.values; init=typemax(eltype(l.dt_faces.values)))
    isfinite(dt_wave) && dt_wave > 0 ? TF(l.max_courant*dt_wave) : TF(Inf)
end

# shallow-film capillary CFL from ω² = (σ h / ρ) k⁴, with k = 2π / Δx, on wetted interior faces thicker than h_crit
@inline capillary_time_step(face, hf, wf, rho, σ, h_crit) = (f = face.id; δ = face.delta;
    joins_cells(face) && wf[f] > zero(wf[f]) && hf[f] > h_crit ? sqrt(rho * δ^4 / ((2 * oftype(δ, π))^2 * σ * max(hf[f], h_crit))) :
    oftype(hf[f], Inf))

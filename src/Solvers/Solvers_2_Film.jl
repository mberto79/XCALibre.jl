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
    phif_U, filmVelocityFlux, filmSurfaceFlux, Df, gNormalf = (faces() for _ ∈ 1:5)
    friction, Sm = cells(), cells()
    h∇PL, Ph, τθw = vectors(), vectors(), vectors()
    U_eqn = Equation(Time(h, U) + Divergence(phif_U, U) + Si(friction, U) == Source(Ph) + Source(τθw); region)
    divSurfaceFlux = bind!(region, div(filmSurfaceFlux))
    # h convection stays without the gradient: film_flux! rebuilds the conservative flux from the face weights
    h_eqn = Equation(Time(h) + Divergence(h_divergence, filmVelocityFlux, h) - Laplacian(Df, h) == -Source(divSurfaceFlux.result) + Source(Sm);
        region, relaxation=FieldRelaxation(), bounds=(zero(TF), typemax(TF)))
    m = Elimination(U_eqn; region, memory=NoFluxMemory())

    given(f) = Grad(f; region, bcs=Prefilled(), buffer=f)
    PLf, P_hydrf, w, U_star = faces(), faces(), cells(), vectors()
    hface = bind!(region, face(h; buffer=hf))
    Δh = bind!(region, div(NormalGradient(hface)))
    P_surface = bind!(region, face(@field(coeffs.sigma*Δh)))
    ∇PL, ∇P_hydr, ∇P_surf = given(PLf), given(P_hydrf), given(P_surface.result)
    ∇p_gas = Grad(p_gas; region, scheme=LeastSquares(), bcs=CellsOnly()) # exact for the uniform pressure of a gas on a curved surface
    Uface, U_starface = (bind!(region, face(u; bcs=U, buffer=Uf)) for u ∈ (U, U_star))

    mode, (; h_crit) = Ref(coeffs.wetting_mode), coeffs
    wetted_edge = @field wetting(mode, hf, h_crit) # the wetting of the boundary faces is that of their thickness
    wface = bind!(region, face(w; bcs=wetted_edge))
    ∇w = Grad(w; region, scheme=schemes.h.gradient, bcs=wetted_edge, buffer=wface.result)
    w_least = bind!(region, face(w, Smallest(); bcs=wetted_edge))
    # no film leaves a dry cell: a flux takes the wetting of the cell it comes from
    w_velocity, w_surface = (bind!(region, face(w, Upwind(); flux=F, bcs=wetted_edge)) for F ∈ (phif, filmSurfaceFlux))
    # a film enters only where its thickness is given, and passes no wall or symmetry plane
    phi_least = by_condition(bc -> bc isa AbstractDirichlet ? -Inf : 0, boundaries.h; region, inside=TF(-Inf))
    phi_most = by_condition(bc -> bc isa Union{Wall,Symmetry} ? 0 : Inf, boundaries.h; region, inside=TF(Inf))
    free = by_condition(!fixes_value, boundaries.U; region, inside=true)

    surfaceNormal, gravityTangent, wall_face_velocity = vectors(), vectors(), FaceVectorField(mesh)
    normalf = bind!(region, face(surfaceNormal, Midpoint(); bcs=nothing))
    on_geometry!(region, () -> begin
        G = checked_gravity(mesh, coeffs.gravity)
        film_normals!(surfaceNormal, mesh, G)
        interpolate!(normalf)
        @. gravityTangent = tangential(G, surfaceNormal)
        @. gNormalf = G ⋅ normalize(normalf)
        wall_velocity!(wall_velocity, coeffs.wall_motion, mesh.cell_centre)
        wall_velocity!(wall_face_velocity, coeffs.wall_motion, mesh.faces.centre)
    end)

    # the end of a step computes them for the next (start! only for the first)
    foreach(((n, f),) -> restart_data!(region, n, f; oriented=true), (:phif => phif, :phif_U => phif_U, :film_flux => film_flux))
    foreach(((n, f),) -> restart_data!(region, n, f),
        (:Δh => Δh.result, :P_surff => P_surface.result, :w => w, :wf => wface.result, :wcf => w_least.result,
        :hf => hf, :P_hydrf => P_hydrf, :tau_gas => tau_gas, :p_gas => p_gas))

    film = (; model, U, h, hf, coeffs, closure, rho=rho[1], nu=nu[1], U_eqn, h_eqn, phif, phif_U, film_flux, filmVelocityFlux,
        filmSurfaceFlux, divSurfaceFlux, Df, friction, Ph, h∇PL, τθw, tau_gas, p_gas, ∇p_gas, PLf, ∇PL, P_hydrf, ∇P_hydr, P_surface, ∇P_surf, U_star, Uface, U_starface,
        hface, Δh, w, wface, ∇w, w_least, w_velocity, w_surface, phi_least, phi_most, free, m, surfaceNormal, gravityTangent, gNormalf, wall_velocity,
        wall_face_velocity, h_floor=TF(algorithm.h_floor), capillary_dt=capillary_time_step(region, boundaries.h, wface.result, hf, rho[1], coeffs))
    film_state!(film) # the limits of the first time step read it
    film
end
# the wetting, pressures and fluxes of the thickness and velocity
film_state!(film) = (thickness_state!(film); volume_flux!(film, film.Uface); convecting_flux!(film))

# the wetting and the pressures of the thickness: hydrostatic, and that of surface tension, σ ∇²h
function thickness_state!((; h, coeffs, rho, P_hydrf, P_surface, hface, Δh, w, wface, w_least, gNormalf))
    interpolate!(hface)
    @. w = wetting($(Ref(coeffs.wetting_mode)), h, coeffs.h_crit)
    interpolate!(wface)
    interpolate!(w_least)
    div!(Δh)
    interpolate!(P_surface)
    @. P_hydrf = rho*hface*gNormalf
end

# the flux h_f u⋅S of the film moving at the velocity `uf` views, by its volume flux u⋅S
function volume_flux!((; hf, filmVelocityFlux, film_flux, phif, w_velocity, phi_least, phi_most), uf)
    flux!(phif, uf)
    @. phif = clamp(phif, phi_least, phi_most)
    interpolate!(w_velocity)
    @. filmVelocityFlux = phif*w_velocity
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

courant_criteria((; film_flux, hf, coeffs)::Bound{<:FilmPISO}) = (ConvectiveCo(), FluxCo(:film, @field(abs(film_flux)/max(abs(hf), $(max(coeffs.h_crit, floatmin(coeffs.h_crit)))))))
time_step_limits(s::Bound{<:FilmPISO}) = (CapillaryLimit(s.region, s.capillary_dt, s.coeffs.sigma, s.params.max_capillary_courant),)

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
function film_forces!((; h, U, friction, closure, nu, rho, h_floor, coeffs, PLf, ∇PL, P_hydrf, P_surface, ∇w, ∇p_gas, Ph, h∇PL, τθw,
        tau_gas, gravityTangent, surfaceNormal, wall_velocity))
    c = Ref(closure)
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

# the normals out of the film, those of a mesh in the x-y plane against gravity, on either side of it
film_normals!(n, mesh, G) = (cell_normals!(n, mesh); isnothing(mesh.cell_normal) && (n .= against.(Ref(G), n)); exchange!(mesh, n); n)
@inline against(G, n) = G ⋅ n > zero(n[1]) ? -n : n

# the velocity of the wall under the film at the points `x`
wall_velocity!(U, ::Nothing, x) = nothing # at rest
wall_velocity!(U, velocity, x) = U .= Ref(SVector{3,value_type(U)}(velocity))
wall_velocity!(U, motion::RigidRotation, x) = U .= ModelPhysics.Frame(motion, value_type(U)).(x)

# the wetted fraction of a cell of film thickness h
@inline wetting(::Val{:allwet}, h, h_crit) = one(h)
@inline wetting(::Val{:smooth}, h, h_crit) = (s = clamp(h/max(h_crit, eps(h_crit)), zero(h), one(h)); s*s*(3 - 2*s))
@inline wetting(mode, h, h_crit) = ifelse(h > h_crit, one(h), zero(h))

# NEW SECTION: film fluxes

# the fluxes along the surface besides the convection: the gravity of a film that lies on its wall as the diffusivity -r_f h_f² w_f (G·n_f) of the thickness
# equation, and explicit, that of a hanging film, whose diffusivity is negative, and that of surface tension, r_f h_f² w_f A ∂P/∂n / ρ. Both scale with the time
# step through r and are zero where the velocity is given, so that the inflow is
function film_surface_flux!((; filmSurfaceFlux, m, hf, wface, w_least, w_surface, P_surface, hface, Df, gNormalf, free, rho))
    F, ∂P∂n, ∂h∂n = filmSurfaceFlux, NormalGradient(P_surface), NormalGradient(hface)
    @. Df = -(free*m.rf*hf^2*w_least*gNormalf)
    @. F = free*m.rf*hf^2*wface*∂P∂n/rho - min(Df, 0)*∂h∂n
    @. Df = max(Df, 0)
    interpolate!(w_surface)
    @. F = F*w_surface
end

# the flux that moved the thickness: the explicit part, and the convection and gravity diffusion of its equation
function film_flux!((; film_flux, filmSurfaceFlux, h_eqn))
    @. film_flux = filmSurfaceFlux
    add_flux!(film_flux, h_eqn)
end

# NEW SECTION: film time-step constraints

# shallow-film capillary bound, off when σ = 0
struct CapillaryLimit{R,F,S,T} <: TimeStepLimit
    region::R
    dt::F
    sigma::S
    max_courant::T
end
max_time_step(l::CapillaryLimit, model) = l.sigma > 0 ? l.max_courant*minimum(l.region, l.dt) : oftype(l.sigma, Inf)

# shallow-film capillary CFL from ω² = (σ h / ρ) k⁴, with k = 2π / Δx, on wetted faces between two cells thicker than h_crit
function capillary_time_step(region, bcs, wf, hf, rho, (; sigma, h_crit))
    δ, joined, c = FaceScalarField(region), by_condition(Returns(false), bcs; region, inside=true), rho/(sigma*(2π)^2)
    on_geometry!(region, () -> cell_distance!(δ, mesh(region)))
    @field ifelse(joined & (wf > 0) & (hf > h_crit), sqrt(c*δ^4/max(hf, h_crit)), Inf)
end

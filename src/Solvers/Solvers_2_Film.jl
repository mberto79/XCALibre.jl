export FilmPISO

"""
    FilmPISO(; inner_loops=2, max_capillary_courant=1.0, h_floor=1e-15)

The thickness and velocity of an `EFM` flow, coupled by `inner_loops` correctors per step. `h` is convected by its scheme, by default `LUST()`:
under `Linear()` it is free to oscillate from cell to cell. The step is at most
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
fields(::FilmPISO) = (w=FieldSpec(ScalarField; units=SI.dimensionless, solved=false, predicted=false), phif_U=work_field(FaceScalarField; restart=true)) # the wetting; the flux that carries U
default_schemes(::FilmPISO) = (h=Schemes(divergence=LUST()), p_gas=Schemes(gradient=LeastSquares())) # exact for the uniform pressure of a gas on a curved surface

@maths courant_criteria((; film_flux, h, h_crit)::FilmPISO) = (ConvectiveCo(), FluxCo(:film, abs(film_flux)/max(abs(h), max(h_crit, floatmin(h_crit)))))
# of a capillary wave of a shallow film, ω² = (σh/ρ)k⁴ with k = 2π/Δx, on the wet faces between two cells
@maths function time_step_limits((; h, rho, sigma, h_crit, delta, max_capillary_courant, self)::FilmPISO)
    joined = by_condition(Returns(false), h; inside=true)
    dt = ifelse(joined & (wetted(self) > 0) & (h > h_crit), sqrt(rho*delta^4/(sigma*(2π)^2*max(h, h_crit))), Inf)
    (CapillaryLimit(self.region, at_faces(dt), sigma, max_capillary_courant),)
end

@maths function start!((; U, h, w, phif, film_flux, wall_velocity, wall_motion, centre, self)::FilmPISO)
    any(bc -> bc isa Union{Neumann,NeumannFunction}, conditions(self.region, h)) && throw(ArgumentError("a Neumann condition of the thickness of a film is not implemented: " *
        "use Dirichlet, Extrapolated, Zerogradient, Wall or Symmetry"))
    wall_velocity .= once(wall_moving_with, wall_motion, value_type(U)).(centre)
    w .= wetted(self)
    phif .= passable(self, flux(U))
    film_flux .= wet_flux(self)*h
    carry_momentum!(self)
end

# ∂(hU)/∂t + ∇⋅(βhU⊗U) + K(U - U_w) = -h∇ₛp_L/ρ + hG_t + the shear and the pressure of the gas + the contact line, and ∂h/∂t + ∇⋅(hU) = 0 with the pressure
# p_L = -ρhG_n - σ∇²h of the liquid, whose gradient drives the thickness in it
@maths function iterate!((; U, h, w, phif, phif_U, film_flux, wall_velocity, wall_motion, centre, tau_gas, p_gas, rho, nu, sigma, beta, theta_m, h_crit, h_floor, inner_loops,
        turbulence, gravity, area, self)::FilmPISO)
    wall_velocity .= once(wall_moving_with, wall_motion, value_type(U)).(centre)
    n, G = film_normal(self), once(checked_gravity, mesh(self.region), gravity)
    wet = wetted(self)
    G_n = G ⋅ normalize(mean(n; scheme=Midpoint()))
    p_σ = sigma*div(normal_gradient(h)*area)
    ∇p_L = grad(-rho*h*G_n - p_σ)

    speed, depth = norm(U - wall_velocity), max(h, h_floor)
    K = wall_friction.(turbulence, speed, depth, nu)
    # the shear of the gas acts on the surface and, by the profile it gives the film, on the wall
    gas = (1 + wall_share.(turbulence, speed, depth, nu))*tau_gas/rho - h*tangential(grad(p_gas; cells_only=true), n)/rho
    line = h/(h + h_crit)*beta*sigma/rho*(1 - cosd(theta_m))*grad(wet; like=h)
    U_eqn = Time(h, U) + Divergence(phif_U, U) + Si(K, U) == h*tangential(G, n) + K*wall_velocity + gas + line
    solve!(U_eqn; force=-h*∇p_L/rho)
    U .= tangential(U, n)

    H, r = split_pressure(U_eqn)
    k = by_condition(!fixes_value, U; inside=true)*r*h^2 # none where the velocity is given, so that the inflow is
    D = -k*mean(wet; scheme=Smallest())*G_n # of the gravity of a film that lies on its wall; that of a hanging one is negative, and explicit
    D⁺, F = max(D, 0), similar(film_flux)
    h_eqn = Time(h) + Divergence(wet_flux(self), h) - Laplacian(D⁺, h) == -div(F)
    for i ∈ 1:inner_loops
        phif .= passable(self, flux(mean(tangential(H, n); conditions=U)))
        F .= (k*wet*normal_gradient(p_σ; like=h)/rho - min(D, 0)*normal_gradient(h))*area
        F .= F*upwind(wet, F)
        solve!(h_eqn; relaxation=FieldRelaxation(), bounds=(0, Inf))
        film_flux .= F + flux(h_eqn) # what moved the thickness carries the momentum
        relax!(h_eqn; final=last_pass(self) && i == inner_loops)
        U .= tangential(H - r*h/rho*tangential(∇p_L, n), n)
    end
    w .= wet
    U .= U*w
    carry_momentum!(self)
end
@maths carry_momentum!((; U, h, nu, h_floor, phif_U, film_flux, wall_velocity, turbulence)::FilmPISO) =
    phif_U .= momentum_factor.(turbulence, U, wall_velocity, max(h, h_floor), nu)*film_flux

# NEW SECTION: the wetted surface

# the wetted fraction where the film has the thickness h, on a boundary face that of its condition
@maths wetted((; h, wetting_mode, h_crit)::FilmPISO) = stored(wetting.(wetting_mode, h, h_crit))
@inline wetting(::Val{:allwet}, h, h_crit) = one(h)
@inline wetting(::Val{:smooth}, h, h_crit) = (s = clamp(h/max(h_crit, eps(h_crit)), zero(h), one(h)); s*s*(3 - 2*s))
@inline wetting(mode, h, h_crit) = ifelse(h > h_crit, one(h), zero(h))

# no film leaves a dry cell: a flux takes the wetting of the cell it comes from
@maths wet_flux((; phif, self)::FilmPISO) = phif*upwind(wetted(self), phif)
# a film enters only where its thickness is given, and passes no wall or symmetry plane
@maths passable((; h)::FilmPISO, ϕ) = clamp(ϕ, by_condition(bc -> gives_value(bc) ? -Inf : 0, h; inside=-Inf), by_condition(bc -> impermeable(bc) ? 0 : Inf, h; inside=Inf))

# the normals out of the film, those of a mesh in the x-y plane against gravity, on either side of it
@maths film_normal((; gravity, self)::FilmPISO) = surface_normal(self.region, gravity)
surface_normal(region, G) = made_with_geometry(n -> film_normals!(n, mesh(region), G), region, :film_normal; F=VectorField)
film_normals!(n, mesh, G) = (cell_normals!(n, mesh); isnothing(mesh.cell_normal) && (n .= against.(Ref(G), n)); exchange!(mesh, n); n)
@inline against(G, n) = G ⋅ n > zero(n[1]) ? -n : n

# the velocity of the wall under the film at a point
struct WallMotion{M}
    motion::M
end
@inline ((; motion)::WallMotion)(x) = motion(x)
@inline (::WallMotion{Nothing})(x) = zero(x)
@inline ((; motion)::WallMotion{<:SVector})(x) = motion
wall_moving_with(::Nothing, T) = WallMotion(nothing)
wall_moving_with(velocity, T) = WallMotion(SVector{3,T}(velocity))
wall_moving_with(motion::RigidRotation, T) = WallMotion(ModelPhysics.Frame(motion, T))

# NEW SECTION: the capillary limit of the time step

struct CapillaryLimit{R,F,S,T} <: TimeStepLimit
    region::R
    dt::F
    sigma::S
    max_courant::T
end
max_time_step(l::CapillaryLimit, model) = l.sigma > 0 ? l.max_courant*minimum(l.region, l.dt) : oftype(l.sigma, Inf) # none without surface tension

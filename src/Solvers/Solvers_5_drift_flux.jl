# NEW SECTION: the drift of a DriftFlux flow

# the dispersed phase drifts through the continuous one: its velocity from drag and buoyancy, turbulent dispersion, and the
# stress the relative motion adds to the momentum of the mixture
struct Drift{V,VF,G,F,R,D,GA,S,T,P} <: RelativeMotion
    velocity::V     # Ur
    face_velocity::VF
    ∇velocity::G
    flux::F         # Ur⋅S
    alphaf::F
    dUdt::R         # of the pass before, as Ur
    DUDt::D
    ∇alpha::GA
    stress::S       # its divergence
    tau::T          # ρ_d d²/18μ_c
    flow::P         # the DriftFlux
end
function relative_motion(flow::DriftFlux, algorithm, state, ∇U, ∇alpha)
    (; model, region) = state
    (; U) = model.flow
    mesh = model.domain
    continuous, dispersed = values(params(model.material).phases)
    Ur, Urf = VectorField(mesh), FaceVectorField(mesh)
    dUdt = rate(U; region, result=VectorField(mesh))
    restart_data!(region, :Ur, Ur)
    restart_data!(region, :dUdt, dUdt.result)
    Drift(Ur, Urf, Grad(Ur; region, bcs=Prefilled(), buffer=Urf), FaceScalarField(mesh), FaceScalarField(mesh), dUdt,
        material_derivative(dUdt.result, U, ∇U), ∇alpha, VectorField(mesh),
        dispersed.rho*flow.diameter^2/(18*dynamic_viscosity(continuous)), flow) # assumes constant values for now
end

# [0, 1], so a uniform α keeps its drift flux
alpha_bounds(::Drift) = (0, 1)
momentum_sources(D::Drift) = -Source(D.stress)
finish_pass!(D::Drift) = ddt!(D.dUdt)

function update_motion!(D::Drift, solver)
    (; model, phif, region) = solver
    (; alpha) = model.flow
    mesh = model.domain
    continuous, dispersed = values(params(model.material).phases)
    Ur, flow = D.velocity, Ref(D.flow)
    @. Ur = drift_velocity(Ur, alpha, $(model.material.rho), $(continuous.rho), $(dispersed.rho),
        $(dynamic_viscosity(continuous)), $(D.tau), $(D.DUDt), $flow)
    turbulent_dispersion!(D.velocity, alpha, D.∇alpha, model.turbulence, D.flow)
    drift_face_velocity!(region, D.face_velocity, D.velocity, D.∇velocity, phif)
    flux!(mesh, D.flux, D.face_velocity)
end

# van Leer, none through a boundary face but a connection (gradient from the connection's value)
function drift_face_velocity!(region, Urf, Ur, ∇Ur, phif)
    interpolate!(region, Urf, Ur)
    grad!(∇Ur)
    interpolate!(region, Urf, Ur, TVD(VanLeer()), phif; grad=∇Ur)
    zero_boundary_faces!(Urf, region_mesh(region))
end

# the drift of the dispersed phase 1 - α, with α upwind by the sign of the drift flux
function relative_flux!(ϕ_r, D::Drift, solver)
    interpolate!(solver.region, D.alphaf, solver.model.flow.alpha, Upwind(), D.flux)
    @. ϕ_r = -D.flux*D.alphaf*(1 - D.alphaf)
end

mass_flux!(F, ::Drift, solver) = @. F = solver.phif*solver.model.material.rhof

function phase_forces!(D::Drift, solver)
    (; model) = solver
    ρ1, ρ2 = map(phase -> phase.rho, values(params(model.material).phases))
    drift_stress_divergence!(model.domain, D.stress, model.flow.alphaf, model.material.rhof,
        value_type(model.domain)(ρ1 + ρ2), D.face_velocity)
end

# DU/Dt = ∂U/∂t + (∇U)U
material_derivative(dUdt, U, ∇U) = Pointwise((a, G, u) -> a + G*u, dUdt, ∇U, U)

# the drift velocity of the dispersed phase: Schiller-Naumann drag against the buoyancy of the relative acceleration
# g - DU/Dt, per unit fraction of the continuous phase
@inline function drift_velocity(Ur, α, ρ::T, ρc, ρd, μc, τ, DUDt, flow) where T
    (; gravity, diameter, alpha_min) = flow
    Re = T(ρc)*norm(Ur)*T(diameter)/T(μc)
    f = max(ifelse(Re < T(1000), one(T) + T(0.15)*Re^T(0.687), T(0.0183)*Re), one(T))
    (T(τ)/f)*((T(ρd) - ρ)/T(ρd))*(T.(gravity) - DUDt)/max(α, T(alpha_min))
end

# turbulent dispersion: the drift of the gradient diffusion ν_t/Sc_t ∇α, per α(1 - α)
turbulent_dispersion!(Ur, alpha, ∇alpha, turbulence, (; Sc_t, alpha_min)) =
    Ur .+= turbulent_dispersion.(turbulence.nut, alpha, ∇alpha.result, Sc_t, alpha_min)
@inline turbulent_dispersion(νt::T, α, ∇α, Sc_t, α_min) where T = νt/T(Sc_t)/(max(α, T(α_min))*max(1 - α, T(α_min)))*∇α
turbulent_dispersion!(Ur, alpha, ∇alpha, ::Union{Nothing,Declared{<:Laminar}}, flow) = nothing

# ∇⋅(c (U_r⋅S) U_r)/V per cell, c = α(1 - α)(ρ₁ + ρ₂)/ρ on the faces: the drift stress of the mixture momentum
function drift_stress_divergence!(mesh, vector::VectorField, alphaf, rhof, rho_sum, Urf)
    A, n, V = mesh.faces.area, mesh.faces.normal, mesh.cells.volume
    surface_sum!(vector, mesh) do f, s, i, j
        u, α = Urf[f], alphaf[f]
        c = α*(1 - α)*rho_sum/(rhof[f] + eps(α))
        (c*(u⋅n[f])*A[f]*s)*u
    end
    @. vector = vector/V
end

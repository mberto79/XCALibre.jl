# NEW SECTION: the drift of a DriftFlux flow

# the dispersed phase drifts through the continuous one: its velocity from drag and buoyancy, turbulent dispersion, and the
# stress the relative motion adds to the momentum of the mixture
struct Drift{V,VF,G,F,R,D,GA,S,T,TD} <: RelativeMotion
    velocity::V     # Ur
    face_velocity::VF
    ∇velocity::G
    flux::F         # Ur⋅S
    alphaf::F
    dUdt::R         # of the pass before, as Ur
    DUDt::D
    ∇alpha::GA
    stress::S       # its divergence
    Sc_t::Float64
    tau::T          # ρ_d d²/18μ_c
    diameter::TD
end
function relative_motion(flow::DriftFlux, algorithm, state, ∇U, ∇alpha)
    (; model, region) = state
    (; U) = model.flow
    mesh = model.domain
    continuous, dispersed = values(params(model.material).phases)
    d = flow.diameter
    Ur, Urf = VectorField(mesh), FaceVectorField(mesh)
    dUdt = rate(U; region, result=VectorField(mesh))
    restart_data!(region, :Ur, Ur)
    restart_data!(region, :dUdt, dUdt.result)
    Drift(Ur, Urf, Grad(Ur; region, bcs=Prefilled(), buffer=Urf), FaceScalarField(mesh), FaceScalarField(mesh), dUdt,
        material_derivative(dUdt.result, U, ∇U), ∇alpha, VectorField(mesh), 0.7,
        ConstantScalar(dispersed.rho*d^2/(18.0*dynamic_viscosity(continuous) + eps())), d) # assumes constant values for now
end

# [0, 1], so a uniform α keeps its drift flux
alpha_bounds(::Drift) = (0, 1)
momentum_sources(D::Drift) = -Source(D.stress)
finish_pass!(D::Drift) = ddt!(D.dUdt)

function update_motion!(D::Drift, solver)
    (; model, mdotf, region) = solver
    (; alpha) = model.flow
    mesh = model.domain
    continuous, dispersed = values(params(model.material).phases)
    drift_velocity!(D.velocity, alpha, model.material.rho, params(model.flow).gravity, D.DUDt, ConstantScalar(continuous.rho),
        ConstantScalar(dispersed.rho), ConstantScalar(dynamic_viscosity(continuous)), D.diameter, D.tau)
    turbulent_dispersion!(D.velocity, alpha, D.∇alpha, model.turbulence, D.Sc_t)
    drift_face_velocity!(mesh, D.face_velocity, D.velocity, D.∇velocity, mdotf)
    flux!(mesh, D.flux, D.face_velocity)
end

# van Leer, none through a boundary face but a connection (gradient from the connection's value)
function drift_face_velocity!(mesh, Urf, Ur, ∇Ur, mdotf)
    interpolate!(mesh, Urf, Ur)
    grad!(∇Ur)
    interpolate!(mesh, Urf, Ur, TVD(VanLeer()), mdotf; grad=∇Ur)
    zero_boundary_faces!(Urf, mesh)
end

# the drift of the dispersed phase 1 - α, with α upwind by the sign of the drift flux
function relative_flux!(ϕ_r, D::Drift, solver)
    (; model, config, region) = solver
    interpolate!(model.domain, D.alphaf, model.flow.alpha, Upwind(), D.flux, config.boundaries.alpha, region.clock.time)
    @. ϕ_r = -D.flux*D.alphaf*(1 - D.alphaf)
end

mass_flux!(F, ::Drift, solver) = @. F = solver.mdotf*solver.model.material.rhof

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
function drift_velocity!(Ur, alpha, rho, g, DUDt, rho1, rho2, mu1, d, tau_d)
    foreach_cell(Ur) do i
        Ur[i] = _drift_velocity(Ur[i], alpha[i], rho[i], rho1[i], rho2[i], mu1[i], tau_d[i], d, g - DUDt[i])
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

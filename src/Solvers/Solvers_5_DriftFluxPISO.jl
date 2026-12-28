export DriftFluxPISO

"""
    DriftFluxPISO(; ncorrectors=0, pref=nothing, inner_loops=3, flux_memory=nothing)

Transient flow of a mixture whose dispersed phase drifts through the continuous one (`DriftFlux`): the drift velocity
from drag, buoyancy and the inertia of the grains, the volume fraction as a bounded explicit transport with the drift and the turbulent dispersion, then
a PISO step for `U` and `p_rgh` with the stress of the drift. An `Adaptive` step follows the faster of the two phases. `ncorrectors`, `pref`, `inner_loops`, `flux_memory`: as in [`PISO`](@ref).
"""
@kwdef struct DriftFluxPISO{P,Y<:Union{Nothing,FluxMemory}} <: AbstractAlgorithm
    pref::P = nothing
    inner_loops::Int = 3
    ncorrectors::Int = 0
    flux_memory::Y = nothing
end

accepts(::Type{<:DriftFluxPISO}, flow) = flow isa DriftFlux
default_algorithm(::DriftFlux, ::Transient) = DriftFluxPISO()

function setup(algorithm::DriftFluxPISO, state)
    (; model, region) = state
    (; U, alpha, alphaf, phif) = model.flow
    mesh = model.domain
    ∇alpha = kept!(bind!(region, grad(alpha; buffer=alphaf)))
    gradU = velocity_gradient(region, model.flow)
    (; diameter, Sc_t) = params(model.flow)
    Ur, Urf, stress, ϕ_d = VectorField(mesh), FaceVectorField(mesh), VectorField(mesh), FaceScalarField(mesh)
    dUdt = rate(U; region, result=VectorField(mesh)) # of the pass before
    restart_data!(region, :Ur, Ur)
    restart_data!(region, :dUdt, dUdt.result)
    D = map(/, model.turbulence.nutf, ConstantScalar(value_type(mesh)(Sc_t))) # of the turbulent dispersion
    α_eqn = Equation(Time(alpha) + Divergence(phif, alpha; scheme=Bounded(TVD(VanLeer()))) + FaceFlux(ϕ_d, alpha) - Laplacian(D, alpha) == 0;
        region, integrator=FEuler(), grad=∇alpha, bounds=FluxCorrected((0, 1))) # not local extrema: a uniform α keeps its drift flux
    continuous, dispersed = values(params(model.material).phases)
    mu = dynamic_viscosity(continuous)
    (; mixture_setup(algorithm, state, α_eqn, ∇alpha; gradU, source=-Source(stress))..., ϕ_d, Ur, Urf,
        ∇Ur=Grad(Ur; region, bcs=Prefilled(), buffer=Urf), slip=FaceScalarField(mesh), alpha_slip=FaceScalarField(mesh), D,
        stress, dUdt, DUDt=Pointwise((a, G, u) -> a + G*u, dUdt.result, gradU.result, U), old_Ur=old(region, Ur),
        particle=(; dispersed.rho, tau=dispersed.rho*diameter^2/18mu, reynolds=continuous.rho*diameter/mu)) # Re per m/s
end

courant_criteria(s::Bound{<:DriftFluxPISO}) = (ConvectiveCo(), PhaseCo(s.phif, s.slip, s.alpha_slip, s.D, s.model.domain.face_gDiff))

function iterate!(solver::Bound{<:DriftFluxPISO})
    grad!(solver.∇alpha)
    drift_velocity!(solver)
    drift_flux!(solver)
    advance_alpha!(solver)
    update_models!(solver, AfterPhase()) # the material's mixture of the new alpha first
    derived!(solver)
    mass_flux!(solver)
    drift_stress!(solver)
    piso_step!(solver)
    ddt!(solver.dUdt)
end

# NEW SECTION: the drift of the dispersed phase

# Ur over the step, on the faces, and its flux
function drift_velocity!((; model, region, phif, Ur, old_Ur, Urf, ∇Ur, slip, DUDt, particle))
    Ur .= drift_velocity.(old_Ur, model.flow.alpha, model.material.rho, DUDt, region.clock.dt, Ref(particle), Ref(params(model.flow)))
    drift_face_velocity!(region, Urf, Ur, ∇Ur, phif)
    flux!(model.domain, slip, Urf)
end

# van Leer, none through a boundary face but a connection (gradient from the connection's value)
function drift_face_velocity!(region, Urf, Ur, ∇Ur, phif)
    interpolate!(region, Urf, Ur)
    grad!(∇Ur)
    interpolate!(region, Urf, Ur, TVD(VanLeer()), phif; grad=∇Ur)
    zero_boundary_faces!(Urf, region_mesh(region))
end

# the drift of the dispersed phase 1 - α, with α upwind by the sign of the drift flux
function drift_flux!((; model, region, ϕ_d, slip, alpha_slip))
    interpolate!(region, alpha_slip, model.flow.alpha, Upwind(), slip)
    @. ϕ_d = -slip*alpha_slip*(1 - alpha_slip)
end

# ∇⋅(α(1 - α)ρ₁ρ₂/ρ Ur⊗Ur), the momentum the phases carry relative to the mixture
function drift_stress!((; model, stress, Urf, slip))
    mesh, alphaf, rhof = model.domain, model.flow.alphaf, model.material.rhof
    V = mesh.cells.volume
    ρ1ρ2 = value_type(mesh)(prod(phase_densities(model.material)))
    surface_sum!(stress, mesh) do f, s, i, j
        α = alphaf[f]
        (α*(1 - α)*ρ1ρ2/rhof[f]*slip[f]*s)*Urf[f]
    end
    @. stress = stress/V
end

# dUr/dt = (Uₑ - Ur)/τᵣ over a step: Uₑ balances the drag of Schiller and Naumann and the buoyancy of the relative acceleration
# g - DU/Dt, τᵣ is the response time of the grains under that drag. With Ur = Uₑ the stress of the drift and DU/Dt feed each other
@inline function drift_velocity(old_Ur, α, ρ::T, DUDt, Δt, particle, flow) where T
    ρd, τ, c = T(particle.rho), T(particle.tau), T(particle.reynolds)
    stokes = τ*((ρd - ρ)/ρd)*(T.(flow.gravity) - DUDt)/max(α, T(flow.alpha_min))
    Re = c*norm(stokes)
    r = Re > eps(T) ? drag_reynolds(Re)/Re : one(T) # drag of Stokes over the drag
    (Δt*r*stokes + r*τ*old_Ur)/(Δt + r*τ)
end

# the Reynolds number at which the drag of Schiller and Naumann balances a force that would give `Re_s` under that of Stokes:
# Re f(Re) = Re_s, f = 1 + 0.15 Re^0.687 up to 1000 (Newton from above), 0.0183 Re beyond
@inline function drag_reynolds(Re_s::T) where T
    a, n = T(0.15), T(1.687)
    Re = min(Re_s, (Re_s/a)^inv(n))
    for _ ∈ 1:4
        Re -= (Re + a*Re^n - Re_s)/(1 + a*n*Re^(n - 1))
    end
    ifelse(Re < T(1000), Re, sqrt(Re_s/T(0.0183)))
end

# NEW SECTION: Courant number ½Σ|φ|/V of the faster phase, no slower than the waves of the volume fraction, with Σ D A/δ/V of
# the dispersion

struct PhaseCo{F,S,A,D,G} <: FluxCourant
    flux::F   # of the mixture
    slip::S   # Ur⋅S
    alphaf::A # of the continuous phase
    D::D
    gDiff::G  # A/δ
end
Adapt.@adapt_structure PhaseCo

@inline function face_flux(c::PhaseCo, fID)
    ϕ, s, α = c.flux[fID], c.slip[fID], c.alphaf[fID]
    max(abs(ϕ + α*s), abs(ϕ - (1 - α)*s)) + 2*c.D[fID]*c.gDiff[fID]
end

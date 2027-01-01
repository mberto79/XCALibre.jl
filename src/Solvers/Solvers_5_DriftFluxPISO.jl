export DriftFluxPISO

"""
    DriftFluxPISO(; ncorrectors=0, pref=nothing, inner_loops=3, flux_memory=nothing)

Transient flow of a mixture whose dispersed phase drifts through the continuous one (`DriftFlux`): the drift velocity
from drag, buoyancy and the inertia of the grains, the volume fraction as a bounded explicit transport with the drift and the turbulent dispersion, then
a PISO step for `U` and `p_rgh` with the stress of the drift. An `Adaptive` step follows the mixture and the drift together. `ncorrectors`, `pref`, `inner_loops`, `flux_memory`: as in [`PISO`](@ref).
`U` is the velocity of the mass of the mixture, `(αρ₁U₁ + (1 - α)ρ₂U₂)/ρ`, which its momentum equation takes. The pressure makes the volume flux `phif` free of divergence, that of
`αU₁ + (1 - α)U₂ = U - α(1 - α)(ρ₂ - ρ₁)/ρ Ur`, `Ur = U₂ - U₁` the drift with the dispersion. No drift crosses a boundary, where the two are the same.
"""
@kwdef struct DriftFluxPISO{P,Y<:Union{Nothing,FluxMemory}} <: AbstractAlgorithm
    pref::P = nothing
    inner_loops::Int = 3
    ncorrectors::Int = 0
    flux_memory::Y = nothing
end

accepts(::Type{<:DriftFluxPISO}, flow) = flow isa DriftFlux
default_algorithm(::DriftFlux, ::Transient) = DriftFluxPISO()

default_schemes(::DriftFluxPISO) = (alpha=Schemes(divergence=Bounded(TVD(VanLeer()))), Ur=Schemes(divergence=TVD(VanLeer())))
# the drift velocity, that of the dispersed phase relative to the continuous one, its flux, the flux of U, and ∂U/∂t of the pass before
fields(::DriftFluxPISO) = (; _phase_fluxes()..., Ur=work_field(VectorField; units=SI.velocity, restart=true), drift_flux=work_field(FaceScalarField; units=SI.volume_flux),
    U_flux=work_field(FaceScalarField; units=SI.volume_flux, restart=true), dUdt=work_field(VectorField; units=SI.acceleration, restart=true))

@maths courant_criteria((; alpha, phif, drift_flux, nut, area, delta, Sc_t)::DriftFluxPISO) = (ConvectiveCo(),
    FluxCo(:phase, phase_rate.(phif, drift_flux, 1 - upwind(alpha, drift_flux), upwind(alpha, -drift_flux), nut/Sc_t*area/delta)))

velocity_flux(solver::Bound{<:DriftFluxPISO}) = solver.U_flux

@maths function start!((; phif, U_flux, self)::DriftFluxPISO)
    start_phases!(self)
    U_flux .= phif # no drift yet
end

@maths function iterate!((; U, alpha, phif, mdotf, rho, nu, nut, Ur, drift_flux, U_flux, dUdt, Δt, flow, material, Sc_t, area, self)::DriftFluxPISO)
    Ur .= drift_velocity.(old(Ur), alpha, rho, dUdt + grad(U)*U, Δt, once(grains, material, flow), flow)
    U_r = convected(Ur, phif; boundary=zero(flow.gravity)) # no drift through a boundary
    drift_flux .= flux(U_r)
    # each phase carries its own fraction: the grains along the drift, the fluid they displace against it; nothing enters a full cell or leaves an empty one
    slip = drift_flux*(1 - upwind(alpha, drift_flux))*upwind(alpha, -drift_flux)
    # not within local extrema: a uniform α keeps its drift flux
    advance_fraction!(self, Time(alpha) + Divergence(phif, alpha) + FaceFlux(-slip, alpha) - Laplacian(nut/Sc_t, alpha) == 0, FluxCorrected((0, 1)))

    # ∇⋅(α(1 - α)ρ₁ρ₂/ρ Ur⊗Ur), the momentum the phases carry relative to the mixture
    ρ₁, ρ₂ = phase_densities(material)
    U_eqn = Time(rho, U) + Divergence(mdotf, U) - ViscousStress(rho*(nu + nut), U) == -div(ρ₁*ρ₂/mean(rho)*slip*U_r)
    mass_drift = stored((ρ₂ - ρ₁)/mean(rho)*(slip + mean(nut/Sc_t; boundary=0)*normal_gradient(alpha)*area))
    piso_step!(self, U_eqn, false; mass_drift)
    U_flux .= phif + mass_drift
    dUdt .= ddt(U)
end

# NEW SECTION: the drift of the dispersed phase

# the grains: their density, their response time τ under the drag of Stokes, and their Reynolds number per m/s
function grains(material, flow)
    continuous, dispersed = values(material.phases)
    μ = dynamic_viscosity(continuous)
    (; dispersed.rho, tau=dispersed.rho*flow.diameter^2/18μ, reynolds=continuous.rho*flow.diameter/μ)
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

# what a face adds to the rate at which an explicit step may empty a cell: the volume flux ϕ, the drift v of the fractions α₁ and α₂, and the dispersion, twice d = D A/δ
@inline phase_rate(ϕ, v, α₂, α₁, d) = abs(ϕ) + abs(v)*(α₁ + α₂) + 2*d

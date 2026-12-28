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
    Ur, ϕ_d, slip = VectorField(mesh), FaceScalarField(mesh), FaceScalarField(mesh)
    # of the slip Ur⋅S: van Leer, none through a boundary face but a connection
    Urface = bind!(region, face(Ur, TVD(VanLeer()); flux=phif, grad=Grad(Ur; region, bcs=()), bcs=ConstantVector(mesh)))
    grainface = bind!(region, face(alpha, Upwind(); flux=slip)) # α as the grains carry it
    dUdt = rate(U; region, result=VectorField(mesh)) # of the pass before
    restart_data!(region, :Ur, Ur)
    restart_data!(region, :dUdt, dUdt.result)
    D = @field $(_nutf(model.turbulence))/Sc_t # of the turbulent dispersion
    α_eqn = Equation(Time(alpha) + Divergence(phif, alpha; scheme=Bounded(TVD(VanLeer()))) + FaceFlux(ϕ_d, alpha) - Laplacian(D, alpha) == 0;
        region, integrator=FEuler(), grad=∇alpha, bounds=FluxCorrected((0, 1))) # not local extrema: a uniform α keeps its drift flux
    δ = FaceScalarField(mesh)
    on_geometry!(region, () -> cell_distance!(δ, mesh))
    continuous, dispersed = values(params(model.material).phases)
    mu = dynamic_viscosity(continuous)
    ρ1ρ2, rhof = continuous.rho*dispersed.rho, model.material.rhof
    # ∇⋅(α(1 - α)ρ₁ρ₂/ρ Ur⊗Ur), the momentum the phases carry relative to the mixture
    stress = bind!(region, div(@field(alphaf*(1 - alphaf)*ρ1ρ2/rhof*slip*Urface.result)))
    (; mixture_setup(algorithm, state, α_eqn, ∇alpha; gradU, source=-Source(stress.result))..., ϕ_d, slip, Ur, Urface, grainface, D, δ,
        stress, dUdt, DUDt=@field(dUdt.result + gradU.result*U), old_Ur=old(region, Ur),
        particle=(; dispersed.rho, tau=dispersed.rho*diameter^2/18mu, reynolds=continuous.rho*diameter/mu)) # Re per m/s
end

courant_criteria((; model, phif, slip, grainface, D, δ)::Bound{<:DriftFluxPISO}) = (ConvectiveCo(),
    FluxCo(:phase, @field(faster_phase(phif, slip, $(grainface.result), D*$(model.domain.faces.area)/δ))))

function iterate!(solver::Bound{<:DriftFluxPISO})
    grad!(solver.∇alpha)
    drift_velocity!(solver)
    drift_flux!(solver)
    advance_alpha!(solver)
    update_models!(solver, AfterPhase()) # the material's mixture of the new alpha first
    derived!(solver)
    mass_flux!(solver)
    div!(solver.stress)
    piso_step!(solver)
    ddt!(solver.dUdt)
end

# NEW SECTION: the drift of the dispersed phase

# Ur over the step, on the faces, and its flux
function drift_velocity!((; model, region, Ur, old_Ur, Urface, slip, DUDt, particle))
    Ur .= drift_velocity.(old_Ur, model.flow.alpha, model.material.rho, DUDt, region.clock.dt, Ref(particle), Ref(params(model.flow)))
    flux!(slip, Urface)
end

# the drift of the dispersed phase 1 - α, with α upwind by the sign of the drift flux
function drift_flux!((; ϕ_d, slip, grainface))
    interpolate!(grainface)
    @. ϕ_d = -slip*grainface*(1 - grainface)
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

# the flux of the faster phase, no slower than the waves of the volume fraction, and that of the dispersion, twice d = D A/δ; α of the continuous phase
@inline faster_phase(ϕ, slip, α, d) = max(abs(ϕ + α*slip), abs(ϕ - (1 - α)*slip)) + 2*d

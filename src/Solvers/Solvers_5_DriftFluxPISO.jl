export DriftFluxPISO

"""
    DriftFluxPISO(; ncorrectors=0, pref=nothing, inner_loops=3, flux_memory=nothing)

Transient flow of a mixture whose dispersed phase drifts through the continuous one (`DriftFlux`): the drift velocity from drag and
buoyancy, the volume fraction as a bounded explicit transport with the drift, then a PISO step for `U` and `p_rgh` with the stress of the drift.
An `Adaptive` step follows the faster of the two phases. `ncorrectors`, `pref`, `inner_loops`, `flux_memory`: as in [`PISO`](@ref).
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
    Ur, Urf, stress = VectorField(mesh), FaceVectorField(mesh), VectorField(mesh)
    dUdt = rate(U; region, result=VectorField(mesh)) # of the pass before, as Ur
    restart_data!(region, :Ur, Ur)
    restart_data!(region, :dUdt, dUdt.result)
    ϕ_d = FaceScalarField(mesh)
    α_eqn = Equation(Time(alpha) + Divergence(phif, alpha; scheme=Bounded(TVD(VanLeer()))) + FaceFlux(ϕ_d, alpha) == 0;
        region, integrator=FEuler(), bounds=FluxCorrected((0, 1))) # not local extrema: a uniform α keeps its drift flux
    continuous, dispersed = values(params(model.material).phases)
    (; mixture_setup(algorithm, state, α_eqn, ∇alpha; gradU, source=-Source(stress))..., ϕ_d, Ur, Urf,
        ∇Ur=Grad(Ur; region, bcs=Prefilled(), buffer=Urf), slip=FaceScalarField(mesh), alpha_slip=FaceScalarField(mesh), dUdt,
        DUDt=material_derivative(dUdt.result, U, gradU), stress,
        tau=dispersed.rho*params(model.flow).diameter^2/(18*dynamic_viscosity(continuous)))
end

courant_criteria(s::Bound{<:DriftFluxPISO}) = (ConvectiveCo(), PhaseCo(s.phif, s.slip, s.alpha_slip))

function iterate!(solver::Bound{<:DriftFluxPISO})
    (; model, phif, mdotf, ∇alpha, dUdt) = solver
    grad!(∇alpha)
    drift_velocity!(solver)
    drift_flux!(solver)
    advance_alpha!(solver)
    update_models!(solver, AfterPhase()) # the material's mixture of the new alpha first
    derived!(solver)
    @. mdotf = phif*model.material.rhof
    drift_stress!(solver)
    piso_step!(solver)
    ddt!(dUdt)
end

# NEW SECTION: the drift of the dispersed phase

# Ur from drag, buoyancy and turbulent dispersion, on the faces, and its flux
function drift_velocity!((; model, region, phif, Ur, Urf, ∇Ur, slip, DUDt, tau, ∇alpha))
    (; alpha) = model.flow
    flow = params(model.flow)
    continuous, dispersed = values(params(model.material).phases)
    @. Ur = drift_velocity(Ur, alpha, $(model.material.rho), $(continuous.rho), $(dispersed.rho),
        $(dynamic_viscosity(continuous)), tau, DUDt, $(Ref(flow)))
    turbulent_dispersion!(Ur, alpha, ∇alpha, model.turbulence, flow)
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

# the divergence of the stress the drift adds to the momentum of the mixture
function drift_stress!((; model, stress, Urf))
    drift_stress_divergence!(model.domain, stress, model.flow.alphaf, model.material.rhof,
        value_type(model.domain)(sum(phase_densities(model.material))), Urf)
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

# NEW SECTION: Courant number ½Σ|φ|/V of the faster phase; the volume fraction moves no faster than it

struct PhaseCo{F,S,A} <: FluxCourant
    flux::F   # of the mixture
    slip::S   # Ur⋅S
    alphaf::A # of the continuous phase
end
Adapt.@adapt_structure PhaseCo

@inline function face_flux(c::PhaseCo, fID)
    ϕ, s, α = c.flux[fID], c.slip[fID], c.alphaf[fID]
    max(abs(ϕ + α*s), abs(ϕ - (1 - α)*s))
end

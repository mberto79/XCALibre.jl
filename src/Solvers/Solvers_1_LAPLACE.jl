export HeatConduction

"""
    HeatConduction()

Algorithm for heat conduction, `ρ cₚ ∂T/∂t = ∇·(k∇T)`, built on `energy = Conduction()`: one solve
of `T` per iteration; a `ConductingSolid` whose `cp` or `kappa` is a law of `T` updates them after it. A solid
moving with a `PrescribedMotion` convects `T` by its face flux ϕ: `ρ cₚ ∂T/∂t + ∇·(ρ cₚ ϕ T) = ∇·(k∇T)`.
"""
struct HeatConduction <: AbstractAlgorithm end

built_on(::Type{<:HeatConduction}) = :energy
accepts(::Type{<:HeatConduction}, energy) = energy isa Conduction
default_algorithm(::Conduction, time) = HeatConduction()
supports(::Type{HeatConduction}, ::Union{CrankNicolson,GeneralizedAlpha,BDF2}) = true
distributed_ready(::Type{HeatConduction}) = true

function setup(::HeatConduction, state)
    (; model, config) = state
    petsc_options = get(state, :petsc_options, nothing)
    check_steady_runtime(model, config.runtime)
    (; solvers, schemes, runtime, boundaries) = config
    (; T, Tf) = model.energy
    (; rhocp, rhocpf) = model.material
    source_field = ScalarField(model.domain)
    convection = convection_flux(lookup(state.region, :mdotf), rhocpf, model.domain)
    terms = convected(Time(rhocp, T) - Laplacian(face_conductivity(model.material, model.domain), T), convection, T)
    T_eqn = Equation(terms == -Source(source_field);
        name=:T, region=state.region, bcs=boundaries.T, schemes=schemes.T, solver=solvers.T, runtime, relaxation=nothing,
        petsc_options)
    interpolate!(model.domain, Tf, T)
    (; T_eqn, model, convection)
end

# ρcₚ u·∇T = ∇·(F T) - T ∇·F with F = (ρcₚ)_f ϕ, where the region has a face flux ϕ: a ρcₚ that varies adds no
# T u·∇(ρcₚ); F follows ρcₚ before each solve
convection_flux(::Nothing, rhocpf, mesh) = nothing
function convection_flux(ϕ, rhocpf, mesh)
    F, divF = FaceScalarField(mesh), ScalarField(mesh)
    (; F, divF, ϕ, rhocpf, div=Div(F; mesh, result=divF))
end
convected(terms, ::Nothing, T) = terms
convected(terms, c, T) = terms + Divergence(c.F, T) - Si(c.divF, T)
convect!(::Nothing) = nothing
convect!(c) = (@. c.F = c.rhocpf*c.ϕ; div!(c.div))

slots(::Type{HeatConduction}) = (AfterFlow(),)
restart_flux(::Bound{<:HeatConduction}) = nothing
start!(solver::Bound{<:HeatConduction}) = exchange!(solver.region, solver.model.energy.T)

function iterate!(solver::Bound{<:HeatConduction})
    convect!(solver.convection)
    solve!(solver.T_eqn)
    update_models!(solver, AfterFlow())
end

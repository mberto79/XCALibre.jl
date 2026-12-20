export HeatConduction

"""
    HeatConduction()

Algorithm for heat conduction, `ρ cₚ ∂T/∂t = ∇·(k∇T)`, built on `energy = Conduction()`: one solve
of `T` per iteration; a `ConductingSolid` whose `cp` or `kappa` is a law of `T` updates them after it.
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
    (; rhocp) = model.material
    source_field = ScalarField(model.domain)
    T_eqn = Equation(
        Time(rhocp, T) - Laplacian(face_conductivity(model.material, model.domain), T) == -Source(source_field);
        name=:T, region=state.region, bcs=boundaries.T, schemes=schemes.T, solver=solvers.T, runtime, relaxation=nothing,
        petsc_options)
    interpolate!(model.domain, Tf, T)
    (; T_eqn, model)
end

slots(::Type{HeatConduction}) = (AfterFlow(),)
start!(solver::Bound{<:HeatConduction}) = exchange!(solver.region, solver.model.energy.T)

function iterate!(solver::Bound{<:HeatConduction})
    solve!(solver.T_eqn)
    update_models!(solver, AfterFlow())
end

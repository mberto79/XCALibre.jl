export laplace!, HeatConduction

"""
    laplace!(model, config; output=VTK(), progress=true, petsc_options="")

Solves the heat conduction equation of `energy = Energy{Conduction}()` on `model.domain`, steady
or transient, as `run!(model, config)` does. With a `NonUniform` solid, `k` and `cp` are recomputed
every iteration.

Returns a `NamedTuple` with `T`, the temperature residual of each iteration.
"""
laplace!(model, config; kwargs...) = run!(model, config; kwargs...)

"""
    HeatConduction()

Algorithm for heat conduction, `ρ cₚ ∂T/∂t = ∇·(k∇T)`, built on `energy = Conduction()`: one solve
of `T` per iteration; a `NonUniform` solid updates `k` and `cₚ` after it.
"""
struct HeatConduction <: AbstractAlgorithm end

built_on(::Type{<:HeatConduction}) = :energy
accepts(::Type{<:HeatConduction}, energy) = energy isa Conduction
default_algorithm(::Conduction, time) = HeatConduction()
supports(::Type{HeatConduction}, ::Union{CrankNicolson,BDF2}) = true
distributed_ready(::Type{HeatConduction}) = true

function setup(::HeatConduction, state)
    (; model, config) = state
    petsc_options = get(state, :petsc_options, nothing)
    check_steady_runtime(model, config.runtime)
    (; solvers, schemes, runtime, boundaries) = config
    (; T, Tf) = model.energy
    (; rhocp, rDf) = model.material
    source_field = ScalarField(model.domain)
    T_eqn = Equation(
        Time(rhocp, T) - Laplacian(rDf, T) == -Source(source_field);
        name=:T, region=state.region, bcs=boundaries.T, schemes, solver=solvers, runtime, relaxation=nothing,
        petsc_options)
    interpolate!(model.domain, Tf, T)
    (; T_eqn, model)
end

slots(::Type{HeatConduction}) = (AfterFlow(),)
courant_criteria(::Bound{<:HeatConduction}) = () # no velocity: its models' max_dt limit the step
start!(solver::Bound{<:HeatConduction}) = (exchange!(solver.region, solver.model.energy.T); foreach(derived!, solver.models))

function iterate!(solver::Bound{<:HeatConduction})
    solve!(solver.T_eqn)
    update_models!(solver, AfterFlow())
end

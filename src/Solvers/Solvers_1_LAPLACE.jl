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
default_algorithm(::Conduction, time) = HeatConduction()

function setup(::HeatConduction, state)
    (; model, config) = state
    petsc_options = get(state, :petsc_options, nothing)
    check_distributed_support(:Laplace, model)
    model.time isa Steady ?
        reject_crank_nicolson(config.schemes, "laplace! for a steady model",
            "a steady solve has no time levels; use SteadyState") :
        check_time_schemes(config.schemes)
    check_steady_runtime(model, config.runtime)
    (; solvers, schemes, runtime, boundaries) = config
    (; T, Tf) = model.energy
    (; k, kf, cp, rho, rhocp, rDf) = model.solid
    mesh = model.domain
    source_field = ScalarField(mesh)
    T_eqn = Equation(
        Time(rhocp, T) - Laplacian(rDf, T) == -Source(source_field);
        name=:T, region=state.region, bcs=boundaries.T, schemes, solver=solvers, runtime, relaxation=Explicit(),
        petsc_options)
    energyModel = initialise(model.energy, model, T, rDf, rhocp, k, kf, cp, rho, config; region=state.region)
    interpolate!(Tf, T)
    (; T_eqn, energyModel, model, config)
end

start!(solver::Bound{<:HeatConduction}) = sync!(solver.model.energy.T, solver.model.domain, solver.config)

function iterate!(solver::Bound{<:HeatConduction})
    (; T_eqn, energyModel, model, config) = solver
    solve!(T_eqn)
    if model.solid isa NonUniform
        (; T) = model.energy
        (; k, kf, cp, rho, rhocp, rDf) = model.solid
        energy!(model.energy, model, T, rDf, rhocp, k, kf, cp, rho, config)
    end
end

function ModelPhysics.save_output(model::Physics{T,F,SO,M,Tu,E,D,BI}, outputWriter, iteration, time, config
    ) where {T,F,SO,M,Tu,E<:Conduction,D,BI}
    
    args = (
        ("T", model.energy.T),
    )
    write_results(iteration, time, model.domain, outputWriter, config.boundaries, args...)
end
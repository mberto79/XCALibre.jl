# A new algorithm: copy this file, rename SweptConduction, replace the steps, run it.
# The whole contract is in `?AbstractAlgorithm`; XCALibre's CI runs this file (test/gate/conventions.jl).
using XCALibre
using XCALibre.Testing
import XCALibre.Driver: setup, start!, iterate!, built_on, slots, update_models!

# heat conduction ρcₚ ∂T/∂t = ∇·(k∇T), solved `sweeps` times per outer pass
@kwdef struct SweptConduction <: AbstractAlgorithm
    sweeps::Int = 2
end

built_on(::Type{<:SweptConduction}) = :energy   # the part of Physics it solves
slots(::Type{<:SweptConduction}) = (AfterFlow(),) # where the region's models are updated (energy: Conduction)

# once, at bind: equations and work arrays; everything iterate! uses is returned here
function setup(::SweptConduction, state)
    (; model, config) = state                   # the case's Physics and Configuration
    (; T) = model.energy
    (; rhocp, rDf) = model.solid
    T_eqn = Equation(Time(rhocp, T) - Laplacian(rDf, T) == 0;
        name=:T, region=state.region, bcs=config.boundaries.T, schemes=config.schemes,
        solver=config.solvers, runtime=config.runtime)
    (; T_eqn)
end

# first run only, before the first step: what the first iteration reads
start!(solver::Bound{<:SweptConduction}) = nothing

# one outer pass; the driver owns the clock, the log, stops and output
function iterate!(solver::Bound{<:SweptConduction})
    for _ ∈ 1:solver.params.sweeps
        solve!(solver.T_eqn)
    end
    update_models!(solver, AfterFlow())        # each model at its slot (Conduction: the solid's k(T))
end

# bind, run, step-by-step equals run!, with one and two outer passes per time step
test_algorithm(SweptConduction(), () -> conduction_case(transient=true); outer_loops=(1, 2))

# in a case: run!(model, config; algorithm=SweptConduction(sweeps=3)), or
# sim = Simulation(model, config; algorithm=SweptConduction()); run!(sim); sim.log.T

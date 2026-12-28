# A new algorithm: copy this file, rename SweptConduction, replace the steps, run it.
# The whole contract is in `?AbstractAlgorithm`; XCALibre's CI runs this file (test/gate/conventions.jl).
using XCALibre
using XCALibre.Testing
import XCALibre.Driver: iterate!, built_on, closes_pass

# heat conduction ρcₚ ∂T/∂t = ∇·(k∇T), solved `sweeps` times per outer pass
@kwdef struct SweptConduction <: AbstractAlgorithm
    sweeps::Int = 2
end

built_on(::Type{<:SweptConduction}) = :energy   # the part of Physics it solves
closes_pass(::Type{<:SweptConduction}) = true # each pass updates the region's models (Conduction: the solid's k(T))

# one outer pass; the signature names what it uses, of the case or its own. The driver owns the clock, the log, stops and output.
# `start!`, written the same way, gives what the first iteration reads (a flux) where the fields of the case do not
@maths function iterate!((; T, rhocp, kappaf, sweeps)::SweptConduction)
    for _ ∈ 1:sweeps
        solve!(Time(rhocp, T) - Laplacian(kappaf, T) == 0)
    end
end

# bind, run, step-by-step equals run!, with one and two outer passes per time step
test_algorithm(SweptConduction(), () -> conduction_case(transient=true); outer_loops=(1, 2))

# in a case: sim = Simulation(model, Configuration(; algorithm=SweptConduction(sweeps=3), ...); time); run!(sim); sim.log.T

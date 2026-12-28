# Partial differential equations of your own, solved together: copy this file, rename PhaseField, replace the equations. No flow, no
# material: Physics(; domain, models) runs it on ModelLoop, which only updates models. `pde_template.jl` has one linear equation.
# XCALibre's CI runs this file (test/gate/conventions.jl).
using XCALibre
using XCALibre.Testing
import XCALibre.ModelFramework: fields, units, setup, update!

# the Cahn-Hilliard equation, a mixture φ that parts into its two phases:
#   ∂φ/∂t = ∇·(M∇μ),   μ = φ³ − φ − κ∇²φ
struct PhaseField{T} <: AbstractModel
    M::T
    kappa::T
end

fields(::PhaseField) = (phi=FieldSpec(ScalarField), mu=FieldSpec(ScalarField))
units(::Type{<:PhaseField}) = (M=SI.kinematic_viscosity, kappa=SI.area)

# a term on the unknown of another equation is marked `Implicit`; a coefficient or source that is a function of the unknowns is
# `map(f, φ, ...)`, or the function alone for the unknown of the equation: `Laplacian(φ -> 1 + φ^2, φ)`, `Time(θ, h)`
function setup((; M, kappa)::PhaseField, state)
    (; phi, mu, region) = state
    phi_eqn = Equation(Time(phi) - Implicit(Laplacian(M, mu)) == 0; region)
    mu_eqn = Equation(Si(1, mu) + Implicit(Laplacian(kappa, phi)) == Source(map(φ -> φ^3 - φ, phi)); region)
    (; system=System(phi_eqn, mu_eqn; solver=SolverSetup(solver=Gmres(), rtol=1e-4)))
end

update!(m::Bound{<:PhaseField}) = newton!(m.system; rtol=1e-8)

test_model(PhaseField(1.0, 1e-2))

# phases part from a uniform mixture with a small wave; the walls let nothing through
mesh = test_mesh_2d(24, 24)
walls = [Zerogradient(n) for n ∈ (:left, :right, :bottom, :top)]
model = Physics(domain=mesh, models=(PhaseField(1e-2, 1e-3),))
config = Configuration(schemes=(phi=Schemes(), mu=Schemes()), solvers=(phi=SolverSetup(), mu=SolverSetup()), boundaries=(phi=walls, mu=walls),
    initial=(phi=x -> 0.05cos(2π*x[1])*cos(2π*x[2]), mu=0.0))
sim = run!(Simulation(model, config; time=Transient(Euler(); dt=0.05, iterations=60), output=nothing))

phi = Array(sim[:phi].values)
abs(sum(phi)) < 1e-8 && maximum(phi) > 0.8 || error("expected two phases of equal amount, got $(extrema(phi)) with the sum $(sum(phi))")

# Partial differential equations of your own, solved together: copy this file, rename PhaseField, replace the equations. No flow, no
# material: Physics(; domain, models) runs it on ModelLoop, which only updates models. `pde_template.jl` has one linear equation.
# XCALibre's CI runs this file (test/gate/conventions.jl).
using XCALibre
using XCALibre.Testing
import XCALibre.ModelFramework: fields, units, update!

# the Cahn-Hilliard equation, a mixture φ that parts into its two phases:
#   ∂φ/∂t = ∇·(M∇μ),   μ = φ³ − φ − κ∇²φ
struct PhaseField{T} <: AbstractModel
    M::T
    kappa::T
end

fields(::PhaseField) = (phi=FieldSpec(ScalarField), mu=FieldSpec(ScalarField))
units(::Type{<:PhaseField}) = (M=SI.kinematic_viscosity, kappa=SI.area)

# each equation is that of its first unknown no equation before it has; its terms on the others are implicit too. Coefficients and sources may be
# functions of the unknowns, `Laplacian(1 + phi^2, phi)`, `Time(phi + phi^3)`, and so may what they are made from, `grad(phi)`, `ddt(phi)`
@maths function update!((; phi, mu, M, kappa)::PhaseField)
    phi_eqn = Time(phi) - Laplacian(M, mu) == 0
    mu_eqn = Si(1, mu) + Laplacian(kappa, phi) == phi^3 - phi
    newton!(phi_eqn, mu_eqn; solver=SolverSetup(solver=Gmres(), rtol=1e-4), rtol=1e-8)
end

test_model(PhaseField(1.0, 1e-2))

# phases part from a uniform mixture with a small wave; the walls let nothing through
mesh = test_mesh_2d(24, 24)
walls = [Zerogradient(n) for n ∈ (:left, :right, :bottom, :top)]
model = Physics(domain=mesh, models=(PhaseField(1e-2, 1e-3),))
config = Configuration(schemes=(phi=Schemes(), mu=Schemes()), solvers=(phi=SolverSetup(), mu=SolverSetup()), boundaries=(phi=walls, mu=walls),
    initial=(phi=x -> 0.05cos(2π*x[1])*cos(2π*x[2]), mu=0.0))
sim = run!(Simulation(model, config; time=Transient(Euler(); dt=0.1, iterations=100), output=nothing))

phi = Array(sim[:phi].values)
abs(sum(phi)) < 1e-8 && maximum(phi) > 0.8 || error("expected two phases of equal amount, got $(extrema(phi)) with the sum $(sum(phi))")

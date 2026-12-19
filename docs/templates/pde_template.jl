# A partial differential equation of your own, solved alone: copy this file, rename DiffusionDecay, replace the
# equation. No flow, no material: Physics(; time, domain, models) runs it on ModelLoop, which only updates models.
# XCALibre's CI runs this file (test/gate/conventions.jl).
using XCALibre
using XCALibre.Testing
import XCALibre.ModelFramework: fields, units, setup, update!

# diffusion with first-order decay: ∂φ/∂t − ∇·(D∇φ) + kφ = 0
struct DiffusionDecay{T} <: AbstractModel
    D::T
    k::T
end

fields(::DiffusionDecay) = (phi=FieldSpec(ScalarField),)
units(::Type{<:DiffusionDecay}) = (D=SI.kinematic_viscosity, k=SI.frequency)

function setup(m::DiffusionDecay, state)
    (; phi, region) = state
    eqn = Equation(Time(phi) - Laplacian(ConstantScalar(m.D), phi) + Si(ConstantScalar(m.k), phi) == Source(ConstantScalar(0.0)); region)
    (; eqn)
end

update!(m::Bound{<:DiffusionDecay}) = solve!(m.eqn)

test_model(DiffusionDecay(1.0, 1.0))

# steady, on 0 ≤ x ≤ 1 with φ(0) = 1 and no flux at x = 1: φ = cosh(m(1 − x))/cosh(m), m = √(k/D)
mesh = test_mesh_2d(40, 1; lengths=(1.0, 0.1))
model = Physics(time=Steady(), domain=mesh, models=(DiffusionDecay(1.0, 100.0),))
boundaries = assign(region=mesh, (phi=[Dirichlet(:left, 1.0), Zerogradient(:right), Zerogradient(:bottom), Zerogradient(:top)],))
config = Configuration(solvers=(phi=SolverSetup(solver=Cg(), preconditioner=Jacobi(), convergence=1e-12, relax=1.0, rtol=1e-12),),
    schemes=(phi=Schemes(time=SteadyState),), boundaries=boundaries, hardware=Hardware(backend=CPU(), workgroup=1024),
    runtime=Runtime(iterations=2, write_interval=-1, time_step=1))
sim = cd(() -> run!(Simulation(model, config)), mktempdir())
x = [c[1] for c ∈ mesh.cell_centre]
error = maximum(abs, model.models[1].phi.values .- cosh.(10 .* (1 .- x)) ./ cosh(10))
error < 2e-2 || throw(ErrorException("DiffusionDecay misses the exact solution by $error"))

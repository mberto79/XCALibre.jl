using XCALibre, XCALibre.Testing
using LinearAlgebra, StaticArrays
import XCALibre.ModelFramework: fields, units, setup, update!
import XCALibre.Equations: rate, ddt!

# A water-filled soil under a strip load: the water carries the load at first and passes it to the soil as it drains through the
# surface beside the strip (Biot):
#   ∇·σ(u) = ∇p,   σ = μ(∇u + ∇uᵀ) + λ(∇·u)I,   ∂(p/M + ∇·u)/∂t = ∇·(k∇p)

struct Poroelastic{T} <: AbstractModel
    λ::T
    μ::T
    M::T # storage modulus of the water and the grains
    k::T # mobility, permeability over viscosity
end

fields(::Poroelastic) = (u=FieldSpec(VectorField; units=SI.distance), p=FieldSpec(ScalarField; units=SI.pressure))
units(::Type{<:Poroelastic}) = (λ=SI.pressure, μ=SI.pressure, M=SI.pressure)

function setup((; λ, μ, M, k)::Poroelastic, state)
    (; u, p, region) = state
    ∇p, ∇u = bind!(region, grad(p)), kept!(bind!(region, grad(u)))
    strain = ScalarField(XCALibre.Simulate.mesh(region))
    strain_rate = rate(strain; region, result=zero(strain))
    β = 1/((λ + 2μ)*dt) # what the soil gives way under p: it speeds up the solution and is not part of it
    u_eqn = Equation(-ElasticStress(λ, μ, u) == -Source(∇p.result); region)
    p_eqn = Equation(Time(1/M, p) - Laplacian(k, p) + Si(β, p) - Explicit(Si(β, p)) == -Source(strain_rate.result); region)
    (; ∇p, ∇u, strain, strain_rate, system=System(u_eqn, p_eqn))
end

function update!(m::Bound{<:Poroelastic})
    (; ∇p, ∇u, strain, strain_rate) = m
    newton!(m.system; rtol=1e-6) do
        grad!(∇p)
        grad!(∇u)
        foreach_cell(i -> strain[i] = tr(∇u[i]), strain)
        ddt!(strain_rate)
    end
end

const dt = 5.0 # s
mesh = test_mesh_2d(40, 20; lengths=(10.0, 5.0)) # m
E, ν = 1e7, 0.3
λ, μ = E*ν/((1 + ν)*(1 - 2ν)), E/(2*(1 + ν))
strip(x, t, i) = SVector(0.0, abs(x[1] - 5.0) < 1.5 ? -1e5 : 0.0, 0.0) # 1 bar on the 3 m in the middle

model = Physics(domain=mesh, models=(Poroelastic(λ, μ, 1e10, 1e-9),))
config = Configuration(
    solvers=(u=SolverSetup(solver=Cg(), preconditioner=AMG(), rtol=0.1), p=SolverSetup(solver=Cg(), preconditioner=AMG(), rtol=0.1)),
    schemes=(u=Schemes(gradient=LeastSquares()), p=Schemes()),
    boundaries=(u=[Symmetry(:left), Symmetry(:right), Dirichlet(:bottom, (0, 0, 0)), Traction(:top, strip)],
        p=[Zerogradient(:left), Zerogradient(:right), Zerogradient(:bottom), Dirichlet(:top, 0.0)]),
    initial=(u=(0.0, 0.0, 0.0), p=0.0))
sim = run!(Simulation(model, config; time=Transient(Euler(); dt, iterations=20), output=nothing))
@info "after $(20dt) s" largest_pressure=maximum(sim[:p].values) settlement=-minimum(sim[:u].y.values)

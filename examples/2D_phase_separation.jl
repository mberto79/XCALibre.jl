using XCALibre
import XCALibre.ModelFramework: fields, units, setup, update!

# Two fluids that part from their mixture, the Cahn-Hilliard equation with a mobility that falls in the pure phases:
#   ∂φ/∂t = ∇·(M(1 − φ²)∇μ),   μ = φ³ − φ − κ∇²φ

struct PhaseSeparation{T} <: AbstractModel
    M::T
    kappa::T
end

fields(::PhaseSeparation) = (phi=FieldSpec(ScalarField), mu=FieldSpec(ScalarField))
units(::Type{<:PhaseSeparation}) = (M=SI.kinematic_viscosity, kappa=SI.area)

function setup((; M, kappa)::PhaseSeparation, state)
    (; phi, mu, region) = state
    mobility = map(φ -> M*max(1 - φ^2, 0.01), phi)
    phi_eqn = Equation(Time(phi) - Implicit(Laplacian(mobility, mu)) == 0; region)
    mu_eqn = Equation(Si(1, mu) + Implicit(Laplacian(kappa, phi)) == Source(map(φ -> φ^3 - φ, phi)); region)
    (; system=System(phi_eqn, mu_eqn; solver=SolverSetup(solver=Gmres(), rtol=1e-4)))
end

update!(m::Bound{<:PhaseSeparation}) = newton!(m.system; rtol=1e-8)

mesh = UNV2D_mesh(joinpath(pkgdir(XCALibre, "examples/0_GRIDS"), "laplace_2d_mesh.unv"), scale=0.001)
walls = [Zerogradient(n) for n ∈ (:left_wall, :right_wall, :bottom_wall, :upper_wall)]
noise(x) = 0.05*sin(1e3*x[1] + 7e2*x[2])*cos(4e2*x[1] - 9e2*x[2])

model = Physics(domain=mesh, models=(PhaseSeparation(1e-5, 1e-6),))
config = Configuration(solvers=(phi=SolverSetup(), mu=SolverSetup()), schemes=(phi=Schemes(), mu=Schemes()),
    boundaries=(phi=walls, mu=walls), initial=(phi=noise, mu=0.0))
sim = run!(Simulation(model, config; time=Transient(BDF2(); dt=0.05, iterations=40), output=nothing))

V = mesh.cell_volume
@info "phases" extrema(sim[:phi].values) mean=sum(sim[:phi].values .* V)/sum(V) initial=sum(noise.(mesh.cell_centre) .* V)/sum(V)

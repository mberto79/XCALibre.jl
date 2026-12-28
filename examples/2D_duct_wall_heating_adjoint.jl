using XCALibre, ForwardDiff
using LinearAlgebra

# Where to heat the wall of a duct: how the temperature of the water that leaves and the pressure drop depend on the temperature of each of
# twenty pieces of the lower wall. The flow is turbulent and buoyant, with wall functions. One run and one adjoint give the twenty derivatives of a
# result; dual numbers through the run or differences would cost a run for a few of them each

mesh = XCALibre.Testing.test_mesh_2d(60, 16; lengths=(3.0, 0.1))
const PIECES = 20
piece(x) = clamp(ceil(Int, PIECES*x[1]/3.0), 1, PIECES)

function duct(T_wall)
    U, k, ω = 0.5, 1e-3, 20.0
    model = Physics(flow=Incompressible(gravity=(0, -9.81, 0)), material=Newtonian(nu=1e-6, rho=1000.0, cp=4180.0, kappa=0.6, beta=2e-4),
        turbulence=KOmegaSST(), energy=SensibleEnthalpy(Tref=293.0), domain=mesh)
    upwind = Schemes(divergence=Upwind())
    solver(relax) = SolverSetup(; relax, rtol=1e-4)
    ends(φ) = [Dirichlet(:left, φ), Zerogradient(:right)]
    walls(bc) = [bc(:bottom), bc(:top)]
    config = Configuration(
        solvers=(U=solver(0.7), p=solver(0.3), T=solver(0.9), k=solver(0.7), omega=solver(0.7)),
        schemes=(U=upwind, p=Schemes(), T=upwind, k=upwind, omega=upwind),
        boundaries=(U=[ends([U, 0.0, 0.0]); walls(Wall)], p=[Zerogradient(:left); Dirichlet(:right, 0.0); walls(Wall)],
            T=[ends(293.0); DirichletFunction(:bottom, (x, t, i) -> T_wall[piece(x)]); Zerogradient(:top)],
            k=[ends(k); walls(KWallFunction)], omega=[ends(ω); walls(OmegaWallFunction)], nut=[Extrapolated(:left); Extrapolated(:right); walls(NutWallFunction)]),
        initial=(U=[U, 0.0, 0.0], p=0.0, T=293.0, k=k, omega=ω, nut=k/ω))
    Simulation(model, config; time=Steady(iterations=4000, stop_when=Converged(1e-9)), output=nothing, value_type=eltype(T_wall))
end

outlet_heat = PatchSum(:right, (w, face, T_wall) -> 1000.0*4180.0*w.phif*(w.T - 293.0))
inlet_pressure = PatchSum(:left, (w, face, T_wall) -> 1000.0*w.p*face.area/0.1)

T_wall = fill(323.0, PIECES)
for (name, result) ∈ (("heat taken up (W/m)", outlet_heat), ("pressure at the inlet (Pa)", inlet_pressure))
    dJ = adjoint_gradient(duct, result, T_wall)
    @info "$name: change per kelvin of each piece of the wall" dJ
end

# Purpose of this test is to confirm solver is running in mixture mode without errors.

using XCALibre

grids_dir = pkgdir(XCALibre, "examples/0_GRIDS")
mesh_file = joinpath(grids_dir, "quad40.unv")
mesh = UNV2D_mesh(mesh_file, scale=0.001)

backend = CPU(); workgroup = AutoTune()
mesh_dev = adapt(backend, mesh)

noSlipVelocity = [0.0, 0.0, 0.0]
gravity = [0.0, -9.81, 0.0]

model = Physics(
    time = Transient(),
    flow = DriftFlux(diameter=2.0e-4, gravity=gravity),
    material = TwoPhaseMixture(phase1=Newtonian(rho=1000.0, mu=1.0e-3), phase2=Newtonian(rho=2500.0, mu=1.8e-5)),
    domain = mesh_dev
)

BCs = (
        U = [
            Wall(:inlet, noSlipVelocity),
            Wall(:outlet, noSlipVelocity),
            Zerogradient(:top),
            Wall(:bottom, noSlipVelocity),
        ],
        p_rgh = [
            Zerogradient(:inlet),
            Zerogradient(:outlet),
            Zerogradient(:bottom),
            Dirichlet(:top, 0.0),
        ],
        alpha = [
            Zerogradient(:inlet),
            Zerogradient(:outlet),
            Zerogradient(:bottom),
            Zerogradient(:top),
        ]
    )

schemes = (
    U =     Schemes(divergence=Upwind(), laplacian=Corrected()),
    p =     Schemes(gradient=Gauss(),    laplacian=Corrected()),
    p_rgh = Schemes(gradient=Gauss(),    laplacian=Corrected()),
    alpha = Schemes(divergence=Upwind(), laplacian=Corrected()),
)

solvers = (
    U = SolverSetup(
        solver=Bicgstab(), preconditioner=Jacobi(),
        convergence=1e-7, relax=1.0, rtol=0.0, atol=1.0e-5),
    p_rgh = SolverSetup(
        solver=Cg(), preconditioner=Jacobi(),
        convergence=1e-7, relax=1.0, rtol=0.0, atol=1.0e-5),
    alpha = SolverSetup(
        solver=Bicgstab(), preconditioner=Jacobi(),
        convergence=1e-7, relax=1.0, rtol=0.0, atol=1.0e-5),
)

runtime = Runtime(iterations=5, dt=1.0e-4)
config  = Configuration(algorithm=VOFPISO(cAlpha=0.0), solvers=solvers, schemes=schemes, boundaries=BCs,
    initial = (p = 0.0, U = noSlipVelocity, alpha = Box([0.0, 0.0, -0.5], [0.3, 0.4, 0.5]; inside=1.0)), time = Euler())

sim = Simulation(model, config; runtime = runtime, output = nothing, workgroup = workgroup, progress = false)
cell_volumes = [c.volume for c ∈ mesh.cells]
initial_volume = sum(sim[:alpha].values .* cell_volumes)
run!(sim)

@test all(isfinite, sim.log.Ux.initial_residual)
@test all(isfinite, sim.log.Uy.initial_residual)
@test all(isfinite, sim.log.p_rgh.initial_residual)
@test sum(sim[:alpha].values .* cell_volumes) ≈ initial_volume rtol=1e-6
@test all(-1e-6 .<= sim[:alpha].values .<= 1 + 1e-6)

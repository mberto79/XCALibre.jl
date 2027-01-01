# Steady laminar cylinder: force and mass-balance monitors, a stop when Cd has settled, checkpoints and a restart.
# Run from the repository root: julia --project examples/2D_cylinder_monitors.jl
# Writes log.txt, case.json, postProcessing/*.csv, checkpoints/ and VTK results into a temporary directory.
using XCALibre

mesh = UNV2D_mesh(pkgdir(XCALibre, "examples/0_GRIDS/cylinder_d10mm_5mm.unv"), scale=0.001)
hardware = Hardware(backend=CPU(), workgroup=1024)

velocity = [0.2, 0.0, 0.0]
model = Physics(
    time = Steady(),
    fluid = Fluid{Incompressible}(nu = 1e-3),
    turbulence = RANS{Laminar}(),
    energy = Energy{Isothermal}(),
    domain = mesh
    )

BCs = assign(
    region=mesh,
    (
        U = [Dirichlet(:inlet, velocity), Zerogradient(:outlet), Wall(:cylinder, [0.0, 0.0, 0.0]),
            Extrapolated(:bottom), Extrapolated(:top)],
        p = [Zerogradient(:inlet), Dirichlet(:outlet, 0.0), Wall(:cylinder), Extrapolated(:bottom), Extrapolated(:top)]
    )
)

solvers = (
    U = SolverSetup(solver=Bicgstab(), preconditioner=Jacobi(), convergence=1e-7, relax=0.8, rtol=0.1),
    p = SolverSetup(solver=Cg(), preconditioner=Jacobi(), convergence=1e-7, relax=0.2, rtol=0.01)
)
schemes = (U = Schemes(divergence=Linear), p = Schemes())

# monitors by name: Cd, Cl, Cm of the cylinder (diameter 0.2 m, unit depth, Re = 40) and the flow through each patch
postprocess = [ForceCoefficients(:cylinder; Uref=0.2, Aref=0.2), MassBalance()]

# stop when Cd has settled: its spread over the last 50 iterations below 2e-4 of its mean (about iteration 750)
runtime = Runtime(iterations=1000, write_interval=500, time_step=1,
    stop_when=Converged(:coefficients_cylinder, :Cd; window=50, rtol=2e-4))
config = Configuration(solvers=solvers, schemes=schemes, runtime=runtime, hardware=hardware, boundaries=BCs,
    postprocess=postprocess)

case = mktempdir()
initialise!(model.momentum.U, velocity)
initialise!(model.momentum.p, 0.0)

# first job: 200 iterations, a checkpoint every 100
first_job = Configuration(solvers=solvers, schemes=schemes, hardware=hardware, boundaries=BCs, postprocess=postprocess,
    runtime=Runtime(iterations=200, write_interval=-1, time_step=1))
cd(() -> run!(model, first_job; checkpoint=Checkpoint(every=Iterations(100))), case)

# second job: continues from iteration 200 as if the run had not stopped
sim = cd(() -> Simulation(model, config; restart=LatestCheckpoint(), checkpoint=Checkpoint(every=Iterations(100))), case)
cd(() -> run!(sim), case)

display(describe(sim))                      # the case as data, also written as case.json
F = forces(sim, :cylinder)                 # pressure and viscous force, moment
println("status $(sim.status), Fx = $((F.pressure + F.viscous)[1]) N, files in $case")

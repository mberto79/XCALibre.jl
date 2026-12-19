# Distributed (MPI) version of 2D_cylinder_U.jl; needs XCALibre, PETSc and MPI (PETSc_jll/MPI.jl binaries suffice).
# Install the launcher once: julia --project=<env> -e 'using MPI; MPI.install_mpiexecjl()'
# Run: mpiexecjl -n 4 julia --project=<env> examples/2D_cylinder_U_mpi.jl; writes only probe_wake.csv (write_interval=-1)
using XCALibre, PETSc, MPI

# every rank makes this identical call: rank 0 reads and partitions, the others receive
mesh_dist = distribute() do
    grids_dir = pkgdir(XCALibre, "examples/0_GRIDS")
    UNV2D_mesh(joinpath(grids_dir, "cylinder_d10mm_5mm.unv"), scale=0.001)
end

backend = CPU(); workgroup = 64

# Inlet conditions
velocity = [0.5, 0.0, 0.0]
noSlip = [0.0, 0.0, 0.0]
nu = 1e-3
Re = (0.2*velocity[1])/nu

model = Physics(
    time = Transient(),
    flow = Incompressible(), material = Newtonian(nu = nu),
    domain = mesh_dist
    )

BCs = (
        U = [
                Dirichlet(:inlet, velocity),
                Zerogradient(:outlet),
                Wall(:cylinder, noSlip),
                Extrapolated(:bottom),
                Extrapolated(:top)
        ],
        p = [
                Zerogradient(:inlet),
                Dirichlet(:outlet, 0.0),
                Wall(:cylinder),
                Extrapolated(:bottom),
                Extrapolated(:top)
        ]
    )

solvers = (
    U = SolverSetup(
        solver      = Bicgstab(),
        preconditioner = Jacobi(),
        convergence = 1e-7,
        relax       = 1.0,
        rtol = 0.0,
        atol = 1e-6
    ),
    p = SolverSetup(
        solver      = Cg(),
        preconditioner = Jacobi(),
        convergence = 1e-7,
        relax       = 1.0,
        rtol = 0.0,
        atol = 1e-6,
        itmax = 2000
    )
)

timeScheme = CrankNicolson # or Euler
schemes = (
    U = Schemes(divergence=LUST(), gradient=Gauss()),
    p = Schemes(gradient=Gauss())
)

runtime = Runtime(iterations=1000, dt=0.0025)

# runtime post-processing runs on every rank: the averages cover each rank's own cells and the
# probe is sampled by the rank owning the nearest cell; rank 0 writes probe_wake.csv
monitors = (FieldAverage(:U; name="U_mean", start=AtTime(1.0)),
    Probe(:U, (0.5, 0.0, 0.0); name="probe_wake"))

config = Configuration(
    solvers=solvers, schemes=schemes, boundaries=BCs, initial = (U = velocity, p = 0.0), time = timeScheme())

GC.gc(true)


sim = run!(Simulation(model, config; runtime = runtime, output = nothing, monitors = monitors, workgroup = workgroup))

is_root() && println("done: final residuals Ux=", sim.log.Ux.initial_residual[end],
    " Uy=", sim.log.Uy.initial_residual[end], " p=", sim.log.p.initial_residual[end])

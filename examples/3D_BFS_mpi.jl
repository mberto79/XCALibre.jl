# Distributed (MPI) backward-facing step; needs XCALibre, PETSc and MPI (PETSc_jll/MPI.jl binaries suffice).
# Install the launcher once: julia --project=<env> -e 'using MPI; MPI.install_mpiexecjl()'
# Run: mpiexecjl -n 4 julia --project=<env> examples/3D_BFS_mpi.jl [mesh.unv]; writes parts/, processor<rank>/ and XCALibre.foam
using XCALibre, PETSc, MPI

mesh_file = isempty(ARGS) ?
    joinpath(pkgdir(XCALibre, "examples/0_GRIDS"), "bfs_unv_tet_10mm.unv") : ARGS[1]

# every rank makes this identical call: rank 0 decomposes into `dir` the first time, the rest
# wait, and each then loads only its own part. A decomposition there is reused for the same key.
mesh_dist = distribute(dir=joinpath(pwd(), "parts"), key=(mesh_file, 0.001)) do
    UNV3D_mesh(mesh_file, scale=0.001)
end

backend = CPU(); workgroup = AutoTune()

# Inlet conditions
velocity = [0.5, 0.0, 0.0]
noSlip = [0.0, 0.0, 0.0]
nu = 1e-3
Re = (0.2*velocity[1])/nu

model = Physics(
    time = Steady(),
    flow = Incompressible(), material = Newtonian(nu = nu),
    domain = mesh_dist
    )

BCs = (
        U = [
                Dirichlet(:inlet, velocity),
                Zerogradient(:outlet),
                Wall(:wall, noSlip),
                Zerogradient(:sides),
                Zerogradient(:top)
        ],
        p = [
                Zerogradient(:inlet),
                Dirichlet(:outlet, 0.0),
                Wall(:wall),
                Extrapolated(:sides),
                Extrapolated(:top)
        ]
    )

solvers = (
    U = SolverSetup(
        solver      = Bicgstab(),
        preconditioner = Jacobi(),
        convergence = 1e-7,
        relax       = 0.8,
        rtol = 0.1
    ),
    p = SolverSetup(
        solver      = Cg(),
        preconditioner = Jacobi(), # AMG() needs no extra build; BoomerAMG() needs hypre
        convergence = 1e-7,
        relax       = 0.2,
        rtol = 0.01,
        itmax = 1000
    )
)

gradScheme = Gauss()
divScheme = Upwind()
schemes = (
    U = Schemes(divergence=divScheme, gradient=gradScheme),
    p = Schemes(gradient=gradScheme)
)

runtime = Runtime(iterations=100)

config = Configuration(
    solvers=solvers, schemes=schemes, boundaries=BCs, initial = (U = velocity, p = 0.0))


t = @elapsed sim = run!(Simulation(model, config; runtime = runtime, output = Output(every = Iterations(100), format = OpenFOAM()), workgroup = workgroup))

is_root() && println("done in ", t, " s: final residuals Ux=", sim.log.Ux.initial_residual[end],
    " Uy=", sim.log.Uy.initial_residual[end], " Uz=", sim.log.Uz.initial_residual[end], " p=", sim.log.p.initial_residual[end])

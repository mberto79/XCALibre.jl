using XCALibre
using CUDA

grids_dir = pkgdir(XCALibre, "examples/0_GRIDS")
grid = "taylor_couette_200_10.unv"
mesh_file = joinpath(grids_dir, grid)

mesh = UNV2D_mesh(mesh_file, scale=0.001)

# backend = CUDABackend(); workgroup = 32
backend = CPU(); workgroup = AutoTune()

mesh_dev = adapt(backend, mesh)

rpm = 100
centre = [0,0,0]
axis = [0,0,1]
nu = 1e-3

model = Physics(
    time = Steady(),
    flow = Incompressible(), material = Newtonian(nu = nu),
    domain = mesh_dev
    )

BCs = (
        U = [
            RotatingWall(:inner_wall, rpm=rpm, centre=centre, axis=axis),
            Wall(:outer_wall, [0,0,0]),
        ],
        p = [
            Zerogradient(:inner_wall),
            Wall(:outer_wall),
        ]
    )

schemes = (
    U = Schemes(divergence = Upwind()),
    p = Schemes()
)


solvers = (
    U = SolverSetup(
        solver      = Bicgstab(), # Bicgstab(), Gmres()
        preconditioner = Jacobi(), # ILU0GPU, Jacobi, DILU
        convergence = 1e-7,
        relax       = 0.8,
        rtol = 1e-2
    ),
    p = SolverSetup(
        solver      = Cg(), # Bicgstab(), Gmres(), Cg()
        preconditioner = Jacobi(), # IC0GPU, Jacobi, DILU
        convergence = 1e-7,
        relax       = 0.2,
        rtol = 1e-3
    )
)

runtime = Runtime(
    iterations=5000)

config = Configuration(
    solvers=solvers, schemes=schemes, boundaries=BCs, initial = (U = [0,0,0], p = 0.0))

GC.gc()


@time sim = run!(Simulation(model, config; runtime = runtime, output = Output(every = Iterations(1000)), workgroup = workgroup))

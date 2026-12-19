using XCALibre

grids_dir = pkgdir(XCALibre, "examples/0_GRIDS")
grid = "flatplate_2D_laminar.unv"

mesh_file = joinpath(grids_dir, grid)
mesh = UNV2D_mesh(mesh_file, scale=0.001)

# backend = CUDABackend(); workgroup = 32
backend = CPU(); workgroup = 1024

mesh_dev = adapt(backend, mesh)

velocity = [0.2, 0.0, 0.0]
nu = 1e-5
Re = velocity[1]*1/nu

model = Physics(
    time = Steady(),
    flow = Incompressible(), material = Newtonian(nu = nu),
    domain = mesh_dev
    )

BCs = (
        U = [
            Dirichlet(:inlet, velocity),
            Zerogradient(:outlet),
            Wall(:wall, [0.0, 0.0, 0.0]),
            Extrapolated(:top)
            # Zerogradient(:top)
            # Symmetry(:top)
        ],
        p = [
            Zerogradient(:inlet),
            Dirichlet(:outlet, 0.0),
            Wall(:wall),
            Extrapolated(:top)
            # Zerogradient(:top)
            # Symmetry(:top)
        ]
    )

div = Upwind # Linear, Upwind
schemes = (
    U = Schemes(divergence=div),
    p = Schemes()
)


solvers = (
    U = SolverSetup(
        solver      = Bicgstab(), # Bicgstab(), Gmres()
        preconditioner = Jacobi(),
        convergence = 1e-7,
        relax       = 0.8,
    ),
    p = SolverSetup(
        solver      = Bicgstab(), # Bicgstab(), Gmres()
        preconditioner = Jacobi(),
        convergence = 1e-7,
        relax       = 0.2,
    )
)

runtime = Runtime(iterations=2000)

config = Configuration(
    solvers=solvers, schemes=schemes, boundaries=BCs, initial = (U = velocity, p = 0.0))

GC.gc()


sim = run!(Simulation(model, config; runtime = runtime, output = Output(every = Iterations(1000)), workgroup = workgroup)) # 9.39k allocs

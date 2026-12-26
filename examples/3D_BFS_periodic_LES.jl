using XCALibre
using CUDA

# Large-eddy simulation over a backward-facing step, periodic across the span, with a cross flow

grids_dir = pkgdir(XCALibre, "examples/0_GRIDS")
grid = "BFS_UNV_3D_hex_5mm.unv"
mesh_file = joinpath(grids_dir, grid)
mesh = UNV3D_mesh(mesh_file, scale=0.001)

backend = CUDABackend(); workgroup = 32
# backend = CPU(); workgroup = AutoTune()

mesh_dev = adapt(backend, mesh)

velocity = [1.5, 0.0, 0.8]
at_rest = [0.0, 0.0, 0.0]
nu = 1e-4
Re = velocity[1]*0.1/nu

model = Physics(
    time = Transient(),
    flow = Incompressible(), material = Newtonian(nu = nu),
    turbulence = Smagorinsky(),
    domain = mesh_dev
    )

periodic = (Periodic(:side1, :side2),)

BCs = (
    U = [
        Dirichlet(:inlet, velocity),
        Zerogradient(:outlet),
        Wall(:wall, at_rest),
        Wall(:top, at_rest),
        periodic...
    ],
    p = [
        Zerogradient(:inlet),
        Dirichlet(:outlet, 0.0),
        Wall(:wall),
        Wall(:top),
        periodic...
    ],
    nut = [
        Extrapolated(:inlet),
        Extrapolated(:outlet),
        Dirichlet(:wall, 0.0),
        Dirichlet(:top, 0.0),
        periodic...
    ]
)

schemes = (
    U = Schemes(divergence=LUST(), gradient=Midpoint()),
    p = Schemes(gradient=Midpoint())
)

solvers = (
    U = SolverSetup(
        solver      = Bicgstab(),
        preconditioner = Jacobi(),
        convergence = 1e-7,
        relax       = 1.0,
        rtol = 0.0,
        atol = 1e-5
    ),
    p = SolverSetup(
        solver      = Cg(),
        preconditioner = Jacobi(),
        convergence = 1e-7,
        relax       = 0.7,
        rtol = 0.0,
        atol = 1e-6
    )
)

runtime = Runtime(iterations=500, dt=1e-3)

config = Configuration(
    solvers=solvers, schemes=schemes, boundaries=BCs, initial = (U = [0.0, 0.0, 0.0], p = 0.0), time = Euler())

GC.gc(true)

sim = run!(Simulation(model, config; runtime = runtime, output = Output(every = Iterations(100)), workgroup = workgroup))

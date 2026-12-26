using XCALibre
# using CUDA # Run this if using NVIDIA GPU
# using AMDGPU # Run this if using AMD GPU

grids_dir = pkgdir(XCALibre, "examples/0_GRIDS")
grid = "OF_squareBend/polyMesh"
mesh_file = joinpath(grids_dir, grid)
mesh = FOAM3D_mesh(mesh_file)

backend = CPU(); workgroup = 1024
# backend = CUDABackend(); workgroup = 32 
# backend = ROCBackend(); workgroup = 32

mesh_dev = adapt(backend, mesh)

# Inlet conditions (Mach 0.08)
velocity = [50, 0.0, 0.0]
nu = 1e-3
Re = (0.2*velocity[1])/nu
gamma = 1.4
cp = 1005.0
temp = 1000 # 300.0
pressure = 110000
Pr = 0.7

model = Physics(
    time = Steady(),
    flow = WeaklyCompressible(), material = IdealGas(
        nu = nu,
        cp = cp,
        gamma = gamma,
        kappa = PrandtlNumber(Pr)
        ),
    energy = SensibleEnthalpy(Tref=298.15),
    domain = mesh_dev
    )

boundaries = (
        U = [
            Dirichlet(:inlet, velocity),
            Zerogradient(:outlet),
            Slip(:walls)
        ],
        p = [
            Zerogradient(:inlet),
            Dirichlet(:outlet, pressure),
            Slip(:walls)
        ],
        he = [
            FixedTemperature(:inlet, temp),
            Zerogradient(:outlet),
            Slip(:walls)
        ]
    )

solvers = (
    U = SolverSetup(
        solver      = Bicgstab(),
        preconditioner = Jacobi(),
        convergence = 1e-8,
        relax       = 0.6,
        rtol = 1e-3,
    ),
    p = SolverSetup(
        solver      = Cg(),
        preconditioner = Jacobi(),
        convergence = 1e-7,
        relax       = 0.2,
        limit = (1000.0, 1000000.0),
        rtol = 1e-3,
    ),
    he = SolverSetup(
        solver      = Bicgstab(),
        preconditioner = Jacobi(),
        convergence = 1e-7,
        relax       = 0.2,
        rtol = 1e-2,
    )
)

schemes = (
    U = Schemes(divergence=Bounded(Upwind())),
    p = Schemes(),
    he = Schemes(divergence=Bounded(Upwind()))
)

runtime = Runtime(iterations=1000)

config = Configuration(;
    solvers, schemes, boundaries, initial = (U = [0.0, 0.0, 0.0], p = pressure, T = temp))

sim = run!(Simulation(model, config; runtime = runtime, output = Output(every = Iterations(500)), workgroup = workgroup))

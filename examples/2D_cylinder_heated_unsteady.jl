using XCALibre
# using CUDA # Run this if using NVIDIA GPU
# using AMDGPU # Run this if using AMD GPU

grids_dir = pkgdir(XCALibre, "examples/0_GRIDS")
grid = "cylinder_d10mm_5mm.unv"

mesh_file = joinpath(grids_dir, grid)
mesh = UNV2D_mesh(mesh_file, scale=0.001)

# backend = CUDABackend(); workgroup = 32
backend = CPU(); workgroup = 1024

mesh_dev = adapt(backend, mesh)

# Inlet conditions

velocity = [0.5, 0.0, 0.0]
noSlip = [0.0, 0.0, 0.0]
nu = 1e-4
Re = (0.2*velocity[1])/nu
gamma = 1.4
cp = 1005.0
R = 287.0
temp = 300.0
pressure = 100000
Pr = 0.7

model = Physics(
    time = Transient(),
    flow = WeaklyCompressible(), material = IdealGas(
        mu = Sutherland(mu_ref=1.8e-5, T_ref=288.15, S=110.4),
        cp = cp,
        gamma = gamma,
        kappa = PrandtlNumber(Pr)
        ),
    energy = SensibleEnthalpy(Tref=288.15),
    domain = mesh_dev
    )

BCs =(
        U = [
            Dirichlet(:inlet, velocity),
            Zerogradient(:outlet, 0.0),
            Wall(:cylinder, noSlip),
            Zerogradient(:bottom, 0.0),
            Zerogradient(:top, 0.0)
        ],
        p = [
            Zerogradient(:inlet, 0.0),
            Dirichlet(:outlet, pressure),
            Zerogradient(:cylinder, 0.0),
            Zerogradient(:bottom, 0.0),
            Zerogradient(:top, 0.0)
        ],
        he = [
            FixedTemperature(:inlet, temp),
            Zerogradient(:outlet, 0.0),
            FixedTemperature(:cylinder, 330.0),
            Zerogradient(:bottom, 0.0),
            Zerogradient(:top, 0.0)
        ]
    )

solvers = (
    U = SolverSetup(
        solver      = Bicgstab(), # Bicgstab(), Gmres()
        preconditioner = Jacobi(),
        convergence = 1e-7,
        relax       = 1,
        rtol = 1e-4
    ),
    p = SolverSetup(
        solver      = Cg(), # Bicgstab(), Gmres()
        preconditioner = Jacobi(),
        convergence = 1e-7,
        relax       = 0.8,
        limit = (1000, 1000000),
        rtol = 1e-4
    ),
    he = SolverSetup(
        solver      = Bicgstab(), # Bicgstab(), Gmres()
        preconditioner = Jacobi(),
        convergence = 1e-7,
        relax       = 1,
        rtol = 1e-4
    )
)

schemes = (
    rho = Schemes(),
    U = Schemes(divergence=Upwind(), gradient=Midpoint()),
    p = Schemes(gradient=Midpoint()),
    he = Schemes(divergence=Upwind(), gradient=Midpoint())
)

runtime = Runtime(iterations=1000, dt=0.01)


config = Configuration(
    solvers=solvers, schemes=schemes, boundaries=BCs, initial = (U = velocity, p = pressure, T = temp, rho = pressure/(R*temp)), time = Euler(), algorithm = CPISO(ncorrectors = 1))

GC.gc(true)


sim = run!(Simulation(model, config; runtime = runtime, output = Output(every = Iterations(100)), workgroup = workgroup))
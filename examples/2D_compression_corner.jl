using XCALibre
# using CUDA # Run this if using NVIDIA GPU
# using AMDGPU # Run this if using AMD GPU

grids_dir = pkgdir(XCALibre, "examples/0_GRIDS")
grid = "compression_corner_2d_32_64_SF4.unv"
mesh_file = joinpath(grids_dir, grid)
mesh = UNV2D_mesh(mesh_file, scale=0.001)

backend = CPU(); workgroup = 1024
# backend = CUDABackend(); workgroup = 32
# backend = ROCBackend(); workgroup = 32
mesh_dev = adapt(backend, mesh)

# Inlet/reference conditions (Mach 2 supersonic inflow)
nu = 0.0
gamma = 1.4
cp = 1005.0
R = cp*(1.0 - (1.0/gamma))
cv = cp - R
temp = 1000.0
Tref = 0.0
pressure = 100000.0
Pr = 0.7

M = 2
a = sqrt(gamma*R*temp)
rho = pressure/(R*temp)
Umag = M*a
velocity = [Umag, 0.0, 0.0]

model = Physics(
    time = Steady(),
    flow = Compressible(), material = IdealGas(nu=nu, cp=cp, gamma=gamma, kappa = PrandtlNumber(Pr)),
    energy = SensibleEnthalpy(Tref=Tref),
    # energy = Energy{InternalEnergy}(Tref=Tref),
    domain = mesh_dev
    )

boundaries = (
        U = [
            Dirichlet(:inlet, velocity),
            Zerogradient(:outlet),
            Zerogradient(:top),
            Slip(:wall)
        ],
        p = [
            Dirichlet(:inlet, pressure),
            Zerogradient(:outlet),
            Zerogradient(:top),
            Slip(:wall)
        ],
        he = [
            # Use IEnergy(cv=cv, ...) below when energy = Energy{InternalEnergy}
            FixedTemperature(:inlet, temp),
            # FixedTemperature(:inlet, T=temp, IEnergy(cv=cv, Tref=Tref)),
            Zerogradient(:outlet),
            Zerogradient(:top),
            Slip(:wall)
        ]
    )

atol = 1e-15
rtol = 1e-1
solvers = (
    U = SolverSetup(
        solver = Bicgstab(),
        preconditioner = Jacobi(),
        convergence = 1e-10,
        relax = 0.7,
        rtol = rtol,
        atol = atol
    ),
    p = SolverSetup(
        solver = Bicgstab(),
        preconditioner = Jacobi(),
        convergence = 1e-10,
        relax = 0.3,
        limit = (0.1*pressure, 5*pressure),
        rtol = rtol,
        atol = atol
    ),
    he = SolverSetup(
        solver = Bicgstab(),
        preconditioner = Jacobi(),
        convergence = 1e-10,
        relax = 0.3,
        limit = (800.0, 3000.0),
        rtol = rtol,
        atol = atol
    )
)

divergence = Upwind # BoundedUpwind
schemes = (
    U = Schemes(divergence=divergence),
    p = Schemes(divergence=Upwind()),
    he = Schemes(divergence=divergence)
)

runtime = Runtime(iterations=10000)

config = Configuration(;
    solvers, schemes, boundaries, initial = (U = velocity, p = pressure, T = temp))

GC.gc(true)


sim = run!(Simulation(model, config; runtime = runtime, output = Output(every = Iterations(100), format = VTK()), workgroup = workgroup))

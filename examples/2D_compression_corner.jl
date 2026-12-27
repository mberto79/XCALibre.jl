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
    flow = Compressible(), material = IdealGas(nu=nu, cp=cp, gamma=gamma, kappa = PrandtlNumber(Pr)),
    energy = SensibleEnthalpy(Tref=Tref, T_limits=(800.0, 3000.0)),
    # energy = InternalEnergy(Tref=Tref),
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
        T = [
            Dirichlet(:inlet, temp),
            Zerogradient(:outlet),
            Zerogradient(:top),
            Slip(:wall)
        ]
    )

atol = 1e-15
rtol = 1e-1
solvers = (
    U = SolverSetup(
        relax = 0.7,
        rtol = rtol,
        atol = atol
    ),
    p = SolverSetup(
        solver = Bicgstab(),
        relax = 0.3,
        rtol = rtol,
        atol = atol
    ),
    T = SolverSetup(
        solver = Bicgstab(),
        relax = 0.3,
        rtol = rtol,
        atol = atol
    )
)

divergence = Upwind() # Bounded(Upwind())
schemes = (
    U = Schemes(divergence=divergence),
    p = Schemes(divergence=Upwind()),
    T = Schemes(divergence=divergence)
)

time = Steady(iterations=10000, stop_when=Converged(1e-10))

config = Configuration(;
    algorithm = CSIMPLE(p_limits=(0.1*pressure, 5*pressure)), solvers, schemes, boundaries, initial = (U = velocity, p = pressure, T = temp))

GC.gc(true)


sim = run!(Simulation(model, config; time = time, output = Output(every = Iterations(100), format = VTK()), workgroup = workgroup))

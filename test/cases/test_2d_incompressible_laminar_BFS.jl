using XCALibre
# using CUDA # Run this if using NVIDIA GPU
# using AMDGPU # Run this if using AMD GPU

grids_dir = pkgdir(XCALibre, "examples/0_GRIDS")
grid = "backwardFacingStep_10mm.unv"

mesh_file = joinpath(grids_dir, grid)
mesh = UNV2D_mesh(mesh_file, scale=0.001)
@test typeof(mesh) <: Mesh2

workgroup = workgroupsize(mesh)
backend = CPU()
mesh_dev = adapt(backend, mesh)

# Inlet conditions
Umag = 0.5
velocity = [Umag, 0.0, 0.0]
nu = 1e-3
Re = velocity[1]*0.1/nu

model = Physics(
    time = Steady(),
    flow = Incompressible(), material = Newtonian(nu=nu),
    domain = mesh_dev # mesh_dev  # use mesh_dev for GPU backend
    )

BCs = (
        U = [
            Dirichlet(:inlet, velocity),
            Extrapolated(:outlet),
            Wall(:wall, [0.0, 0.0, 0.0]),
            Symmetry(:top)
        ],
        p = [
            Extrapolated(:inlet),
            Dirichlet(:outlet, 0.0),
            Extrapolated(:wall),
            Symmetry(:top)
        ]
    )

schemes = (
    U = Schemes(divergence = Linear()),
    # U = Schemes(divergence = Upwind),
    p = Schemes()
)

solvers = (
    U = SolverSetup(
        solver = Bicgstab(), # Bicgstab(), Gmres()
        smoother = JacobiSmoother(domain=mesh_dev, loops=5, omega=2/3),
        preconditioner = Jacobi(),
        convergence = 1e-7,
        relax = 0.8,
        rtol = 1e-1,
    ),
    p = SolverSetup(
        solver = Cg(), # Bicgstab(), Gmres()
        smoother = JacobiSmoother(domain=mesh_dev, loops=5, omega=2/3),
        preconditioner = Jacobi(),
        convergence = 1e-7,
        relax = 0.2,
        rtol = 1e-2,
    )
)

runtime = Runtime(
    iterations=100)

# hardware = Hardware(backend=CUDABackend(), workgroup=32)
# hardware = Hardware(backend=ROCBackend(), workgroup=32)

config = Configuration(
    solvers=solvers, schemes=schemes, boundaries=BCs, initial = (U = velocity, p = 0.0))

GC.gc()


sim = run!(Simulation(model, config; runtime = runtime, output = Output(every = Iterations(100)), workgroup = workgroup, progress = false))

inlet = surface_average(sim, :U, :inlet)
outlet = surface_average(sim, :U, :outlet)

@test outlet ≈ 0.5*inlet atol=0.1*Umag
# residuals are taken before each solve (independent of rtol): 43x below the peak at 100 iterations
@test sim.log.p.initial_residual[end] < 5e-2*maximum(sim.log.p.initial_residual)

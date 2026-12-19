
# Step 0. Load libraries
using XCALibre
# using CUDA # Uncomment to run on NVIDIA GPUs
# using AMDGPU # Uncomment to run on AMD GPUs
# using JLD2 # Uncomment to save objects
using ThreadPinning

pinthreads(:cores)

# Step 1. Define mesh
grids_dir = pkgdir(XCALibre, "examples/0_GRIDS")
grid = "OF_pitzDaily/polyMesh"

mesh_file = joinpath(grids_dir, grid)
mesh = FOAM3D_mesh(mesh_file)

# Step 2. Select backend and setup hardware
backend = CPU(); workgroup=AutoTune()
# backend = CUDABackend(); workgroup = 32 # run on NVIDIA GPUs
# backend = ROCBackend(); workgroup = 32 # run on AMD GPUs


mesh_dev = adapt(backend, mesh)  # Move mesh to device (CPU or GPU) 

# Step 3. Flow conditions

U_inlet = 10.0
velocity = [U_inlet, 0.0, 0.0]
k_inlet = 2e-05
nu = 1e-5
Re = velocity[1]*0.1/nu
δt = 1e-05

# Step 4. Define physics

model = Physics(
    time = Transient(),
    flow = Incompressible(), material = Newtonian(nu = nu),
    turbulence = Laminar(),
    # turbulence = Smagorinsky(),
    # turbulence = KEquation(),
    domain = mesh_dev
)

wall_patches = [:upperWall, :lowerWall]

BCs = (
        U = [
            Dirichlet(:inlet, velocity),
            Zerogradient(:outlet),
            Empty(:frontAndBack),
            Wall.(wall_patches, Ref([0.0, 0.0, 0.0]))...
        ],
        p = [
            Zerogradient(:inlet),
            Dirichlet(:outlet, 0.0),
            Empty(:frontAndBack),
            Wall.(wall_patches, Ref(0.0))...
        ],
        k = [
            Dirichlet(:inlet, k_inlet),
            Zerogradient(:outlet),
            Empty(:frontAndBack),
            Dirichlet.(wall_patches, Ref(0.0))...
        ],
        nut = [
            Extrapolated(:inlet),
            Extrapolated(:outlet, 0.0),
            Empty(:frontAndBack),
            Dirichlet.(wall_patches, Ref(0.0))...
        ]
    )

divScheme = Linear # Upwind Linear
schemes = (
    U = Schemes(divergence=divScheme, gradient=Gauss()),
    p = Schemes(divergence=divScheme, gradient=Gauss()),
    k = Schemes(divergence=divScheme, gradient=Gauss())
)


solvers = (
    U = SolverSetup(
        solver      = Bicgstab(), # BicgstabSolver, GmresSolver
        preconditioner = Jacobi(), 
        convergence = 1e-7,
        atol = 1e-5,
        rtol = 0.0;
        relax       = 1.0,
    ),
    p = SolverSetup(
        solver      = Cg(), # BicgstabSolver, GmresSolver
        preconditioner = Jacobi(), 
        convergence = 1e-7,
        atol = 1e-5,
        rtol = 0.0;
        relax       = 0.9,
    ),
    k = SolverSetup(
        solver      = Bicgstab(), # BicgstabSolver, GmresSolver
        preconditioner = Jacobi(), 
        convergence = 1e-7,
        atol = 1e-5,
        rtol = 0.0;
        relax       = 1.0,
    ),
)

# Step 8. Specify runtime requirements
runtime = Runtime(
    # iterations=1, time_step=δt, write_interval=100)
    iterations=500, dt=δt)

# Step 9. Construct Configuration object (initial guess; an LES model with k adds k = k_inlet)
initial_velocity = [0.0, 0.0, 0.0]
config = Configuration(
    solvers=solvers, schemes=schemes, boundaries=BCs, initial = (U = initial_velocity, p = 0.0), time = Euler(), algorithm = PISO(ncorrectors = 0, inner_loops = 2))

# Step 11. Run simulation to compile
sim = run!(Simulation(model, config; runtime = runtime, output = Output(every = Iterations(100), format = OpenFOAM()), workgroup = workgroup));

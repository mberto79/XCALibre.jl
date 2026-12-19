# using Plots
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

# Inlet conditions

# Not working

velocity = [50, 0.0, 0.0]
noSlip = [0.0, 0.0, 0.0]
nu = 1e-3
Re = (0.2*velocity[1])/nu
gamma = 1.4
cp = 1005.0
temp = 1000 # 300.0
pressure = 110000
Pr = 0.7

model = Physics(
    time = Steady(),
    flow = Compressible(), material = IdealGas(
    # fluid = Fluid{WeaklyCompressible}(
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
            # Extrapolated(:outlet),
            # Wall(:walls, noSlip)
            # Symmetry(:walls)
            Slip(:walls)
        ],
        p = [
            Zerogradient(:inlet),
            Dirichlet(:outlet, pressure),
            # Dirichlet(:inlet, pressure),
            # Zerogradient(:outlet),

            # Wall(:walls)
            Slip(:walls)
        ],
        he = [
            FixedTemperature(:inlet, temp),
            Zerogradient(:outlet),
            # Extrapolated(:outlet),
            # Wall(:walls)
            Slip(:walls)
        ]
    )

solvers = (
    U = SolverSetup(
        solver      = Bicgstab(), # Bicgstab(), Gmres()
        preconditioner = Jacobi(),
        convergence = 1e-8,
        relax       = 0.6,
        rtol = 1e-3,
        # atol = 1e-4
    ),
    p = SolverSetup(
        # solver      = Cg(), # Bicgstab(), Gmres(), Cg() # WeaklyCompressible
        solver      = Bicgstab(), # Bicgstab(), Gmres(), Cg() # Compressible
        preconditioner = Jacobi(), # Jacobi DILU
        convergence = 1e-7,
        relax       = 0.2,
        limit = (1000.0, 1000000.0),
        rtol = 1e-3,
        # atol = 1e-4
    ),
    he = SolverSetup(
        solver      = Bicgstab(), # Bicgstab(), Gmres()
        preconditioner = Jacobi(),
        convergence = 1e-7,
        relax       = 0.2,
        # limit = (100.0, 1000.0),
        rtol = 1e-2,
        # atol = 1e-4
    )
)

divergence = Upwind # Upwind LUST
schemes = (
    U = Schemes(divergence=Bounded(Upwind())),
    p = Schemes(divergence=Upwind()),
    he = Schemes(divergence=Bounded(Upwind()))

    # U = Schemes(divergence=divergence),
    # p = Schemes(divergence=divergence),
    # he = Schemes(divergence=divergence)
)

runtime = Runtime(iterations=5000)


config = Configuration(;
    solvers, schemes, boundaries, initial = (U = [0.0, 0.0, 0.0], p = pressure, T = temp))

GC.gc(true)


sim = run!(Simulation(model, config; runtime = runtime, output = Output(every = Iterations(50), format = VTK()), workgroup = workgroup)); #, pref=0.0)



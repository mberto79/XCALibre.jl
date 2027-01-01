using Plots
using XCALibre
# using CUDA


grids_dir = pkgdir(XCALibre, "examples/0_GRIDS")
grid = "cylinder_d10mm_5mm.unv"
mesh_file = joinpath(grids_dir, grid)

mesh = UNV2D_mesh(mesh_file, scale=0.001)

# backend = CUDABackend(); workgroup = 32
backend = CPU(); workgroup = 1024

mesh_dev = adapt(backend, mesh)

# INLET CONDITIONS 

Umag = 2.5
velocity = [Umag, 0.0, 0.0]
noSlip = [0.0, 0.0, 0.0]
nu = 1e-5
νR = 20
Tu = 0.05
k_inlet = 3/2*(Tu*Umag)^2
ω_inlet = k_inlet/(νR*nu)
Re = (0.2*velocity[1])/nu

model = Physics(
    time = Steady(),
    flow = Incompressible(), material = Newtonian(nu = nu, rho = 1.25),
    # turbulence = KOmega(beta_plus=0.09),
    turbulence = KOmega(),
    domain = mesh_dev
    )

BCs = (
        U = [
            Dirichlet(:inlet, velocity),
            Zerogradient(:outlet),
            Extrapolated(:top),
            Extrapolated(:bottom),
            Wall(:cylinder, noSlip)
        ],
        p = [
            Zerogradient(:inlet),
            Dirichlet(:outlet, 0.0),
            Zerogradient(:top),
            Zerogradient(:bottom),
            Wall(:cylinder)
        ],
        k = [
            Dirichlet(:inlet, k_inlet),
            Extrapolated(:outlet),
            Extrapolated(:top),
            Extrapolated(:bottom),
            KWallFunction(:cylinder)
        ],
        omega = [
            Dirichlet(:inlet, ω_inlet),
            Extrapolated(:outlet),
            Extrapolated(:top),
            Extrapolated(:bottom),
            OmegaWallFunction(:cylinder) # need constructor to force keywords
        ],
        nut = [
            Dirichlet(:inlet, k_inlet/ω_inlet),
            Extrapolated(:outlet),
            Extrapolated(:top),
            Extrapolated(:bottom), 
            NutWallFunction(:cylinder)
        ]
    )

limiter = MFaceBased()
schemes = (
    U = Schemes(divergence=Upwind(), gradient=Gauss(), limiter=limiter),
    p = Schemes(gradient=Gauss()),
    k = Schemes(divergence=Upwind(), gradient=Gauss()),
    omega = Schemes(divergence=Upwind(), gradient=Gauss())
)

solvers = (
    U = SolverSetup(
        solver      = Bicgstab(), # Bicgstab(), Gmres()
        preconditioner = Jacobi(),
        convergence = 1e-7,
        relax       = 0.7,
        atol = 0.1
    ),
    p = SolverSetup(
        solver      = Cg(), # Bicgstab(), Gmres()
        preconditioner = Jacobi(), 
        convergence = 1e-7,
        relax       = 0.15,
        atol = 0.01
    ),
    k = SolverSetup(
        solver      = Bicgstab(), # Bicgstab(), Gmres()
        preconditioner = Jacobi(),
        convergence = 1e-7,
        relax       = 0.6,
        atol = 0.1
    ),
    omega = SolverSetup(
        solver      = Bicgstab(), # Bicgstab(), Gmres(), Cg()
        preconditioner = Jacobi(),
        convergence = 1e-7,
        relax       = 0.6,
        atol = 0.1
    )
)

runtime = Runtime(iterations=1000)

config = Configuration(
    solvers=solvers, schemes=schemes, boundaries=BCs, initial = (U = velocity, p = 0.0, k = k_inlet, omega = ω_inlet, nut = k_inlet/ω_inlet), algorithm = SIMPLE(ncorrectors = 1))

GC.gc(true)


sim = run!(Simulation(model, config; runtime = runtime, output = Output(every = Iterations(100)), workgroup = workgroup)); #, pref=0.0)

Fp = forces(sim, :cylinder).pressure
Fv = forces(sim, :cylinder).viscous

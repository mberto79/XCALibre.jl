using XCALibre

grids_dir = pkgdir(XCALibre, "examples/0_GRIDS")
grid = "flatplate_2D_laminar.unv"

mesh_file = joinpath(grids_dir, grid)
mesh = UNV2D_mesh(mesh_file, scale=0.001)

# backend = CUDABackend(); workgroup = 32
backend = CPU(); workgroup = 1024

mesh_dev = adapt(backend, mesh)

velocity = [10, 0.0, 0.0]
nu = 1e-4
Re = velocity[1]*1/nu
cp = 1005.0
gamma = 1.4
Pr = 0.7

k_inlet = 0.375
ω_inlet = 1000

model = Physics(
    time = Steady(),
    flow = WeaklyCompressible(), material = IdealGas(
        nu = nu,
        cp = cp,
        gamma = gamma,
        kappa = PrandtlNumber(Pr)
        ),
    turbulence = KOmega(),
    energy = SensibleEnthalpy(Tref=288.15),
    domain = mesh_dev
    )

BCs = (
        U = [
            Dirichlet(:inlet, velocity),
            Zerogradient(:outlet),
            Wall(:wall, [0.0, 0.0, 0.0]),
            Extrapolated(:top)
            # Symmetry(:top, 0.0)
        ],
        p = [
            Zerogradient(:inlet),
            Dirichlet(:outlet, 100000.0),
            Wall(:wall),
            Extrapolated(:top)
        ],
        he = [
            FixedTemperature(:inlet, 300.0),
            Zerogradient(:outlet),
            FixedTemperature(:wall, 310.0),
            Extrapolated(:top)
        ],
        k = [
            Dirichlet(:inlet, k_inlet),
            Zerogradient(:outlet),
            Dirichlet(:wall, 0.0),
            Extrapolated(:top)
        ],
        omega = [
            Dirichlet(:inlet, ω_inlet),
            Zerogradient(:outlet),
            OmegaWallFunction(:wall),
            Extrapolated(:top)
        ],
        nut = [
            Dirichlet(:inlet, k_inlet/ω_inlet),
            Extrapolated(:outlet),
            Dirichlet(:wall, 0.0), 
            Extrapolated(:top)
        ]
    )

schemes = (
    U = Schemes(divergence=Linear()),
    p = Schemes(divergence=Linear()),
    he = Schemes(divergence=Linear()),
    k = Schemes(divergence=Upwind()),
    omega = Schemes(divergence=Upwind())
)


solvers = (
    U = SolverSetup(
        solver      = Bicgstab(), # Bicgstab(), Gmres()
        preconditioner = Jacobi(),
        convergence = 1e-7,
        relax       = 0.7,
        atol = 1e-1
    ),
    p = SolverSetup(
        solver      = Gmres(), # Bicgstab(), Gmres()
        preconditioner = Jacobi(),
        convergence = 1e-7,
        # relax       = 0.3,
        relax       = 0.2,
        atol = 1e-2
    ),
    he = SolverSetup(
        solver      = Bicgstab(), # Bicgstab(), Gmres()
        preconditioner = Jacobi(),
        convergence = 1e-7,
        relax       = 0.3,
        rtol = 1e-2,
        atol = 1e-1
    ),
    k = SolverSetup(
        solver      = Bicgstab(), # Bicgstab(), Gmres()
        preconditioner = Jacobi(), 
        convergence = 1e-7,
        relax       = 0.6,
        atol = 1e-1
    ),
    omega = SolverSetup(
        solver      = Bicgstab(), # Bicgstab(), Gmres()
        preconditioner = Jacobi(), 
        convergence = 1e-7,
        relax       = 0.6,
        atol = 1e-1
    )
)

runtime = Runtime(iterations=1000)

config = Configuration(
    solvers=solvers, schemes=schemes, boundaries=BCs, initial = (U = velocity, p = 100000.0, T = 300.0, k = k_inlet, omega = ω_inlet, nut = k_inlet/ω_inlet))

GC.gc()


sim = run!(Simulation(model, config; runtime = runtime, output = Output(every = Iterations(100)), workgroup = workgroup)) # 9.39k allocs

Rx, Ry, Rp = sim.log.Ux.initial_residual, sim.log.Uy.initial_residual, sim.log.p.initial_residual
Re = sim.log.he.initial_residual
using Plots
plot(; xlims=(0,1000))
plot!(1:length(Rx), Rx, yscale=:log10, label="Ux")
plot!(1:length(Ry), Ry, yscale=:log10, label="Uy")
plot!(1:length(Rp), Rp, yscale=:log10, label="p")
plot!(1:length(Re), Re, yscale=:log10, label="h")
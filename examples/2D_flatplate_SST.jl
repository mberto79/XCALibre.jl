using XCALibre
# using CUDA

grids_dir = pkgdir(XCALibre, "examples/0_GRIDS")
grid = "kOmegaSST/constant/polymesh"
mesh_file = joinpath(grids_dir, grid)

mesh = FOAM3D_mesh(mesh_file, scale=1)

# backend = CUDABackend(); workgroup = 32
backend = CPU(); workgroup = 1024

mesh_dev = adapt(backend, mesh)

# Turbulence Model
velocity = [10,0,0]
nu = 1e-5
Re = 10*1/nu
νR = 15
Tu = 0.03
k_inlet = 1.08e-3 #3/2*(Tu*velocity[1])^2
ω_inlet = 8675 #k_inlet/(νR*nu)

# model = RANS{KOmegaLKE}(mesh=mesh, viscosity=nu, Tu=Tu)

model = Physics(
    time = Steady(),
    flow = Incompressible(), material = Newtonian(nu = nu),
    turbulence = KOmegaSST(),
    domain = mesh_dev
    )

BCs = (
        U = [
            Dirichlet(:inlet, velocity),
            Zerogradient(:outlet),
            Wall(:topWall, [0.0, 0.0, 0.0]),
            Wall(:bottomWall, [0.0, 0.0, 0.0]),
            # Extrapolated(:top)
            # Zerogradient(:top)
            Empty(:frontAndBack),
            Symmetry(:symmetry)
        ],
        p = [
            Zerogradient(:inlet),
            Dirichlet(:outlet, 0.0),
            Wall(:topWall),
            Wall(:bottomWall),
            # Extrapolated(:top)
            Empty(:frontAndBack),
            Symmetry(:symmetry)
        ],
        k = [
            Dirichlet(:inlet, k_inlet),
            Zerogradient(:outlet),
            Dirichlet(:topWall, 0.0),
            Dirichlet(:bottomWall, 0.0),
            # Extrapolated(:top)
            # Zerogradient(:top)
            Empty(:frontAndBack),
            Symmetry(:symmetry)
        ],
        omega = [
            Dirichlet(:inlet, ω_inlet),
            Zerogradient(:outlet),
            OmegaWallFunction(:topWall),
            OmegaWallFunction(:bottomWall),
            # Extrapolated(:top)
            # Zerogradient(:top)
            Empty(:frontAndBack),
            Symmetry(:symmetry)
        ],
        nut = [
            Dirichlet(:inlet, k_inlet/ω_inlet),
            Extrapolated(:outlet),
            Dirichlet(:topWall, 0.0), 
            Dirichlet(:bottomWall, 0.0), 
            # Extrapolated(:top)
            # Zerogradient(:top)
            Empty(:frontAndBack),
            Symmetry(:symmetry)
        ]
    )

schemes = (
    U = Schemes(divergence=LUST()),
    p = Schemes(divergence=LUST()),
    k = Schemes(divergence=LUST()),
    y = Schemes(gradient=Midpoint()),
    omega = Schemes(divergence=LUST())
)


solvers = (
    U = SolverSetup(
        solver      = Bicgstab(), # Bicgstab(), Gmres()
        preconditioner = Jacobi(),
        convergence = 1e-8,
        relax       = 0.7,
        rtol = 1e-2,
    ),
    p = SolverSetup(
        solver      = Cg(), # Bicgstab(), Gmres(), Cg()
        preconditioner = Jacobi(),
        convergence = 1e-8,
        relax       = 0.2,
        rtol = 1e-3,
    ),
    y = SolverSetup(
        solver      = Cg(), # Bicgstab(), Gmres()
        preconditioner = Jacobi(),
        convergence = 1e-8,
        rtol = 1e-2,
        relax       = 0.9,
    ),
    k = SolverSetup(
        solver      = Bicgstab(), # Bicgstab(), Gmres()
        preconditioner = Jacobi(),
        convergence = 1e-8,
        relax       = 0.3,
        rtol = 1e-2,
    ),
    omega = SolverSetup(
        solver      = Bicgstab(), # Bicgstab(), Gmres()
        preconditioner = Jacobi(),
        convergence = 1e-8,
        relax       = 0.3,
        rtol = 1e-2,
    )
)

runtime = Runtime(
    iterations=1000)

config = Configuration(
    solvers=solvers, schemes=schemes, boundaries=BCs, initial = (U = velocity, p = 0.0, k = k_inlet, omega = ω_inlet, nut = k_inlet/ω_inlet))

GC.gc()


sim = run!(Simulation(model, config; runtime = runtime, output = Output(every = Iterations(10)), workgroup = workgroup)); #, pref=0.0) # 9.39k allocs



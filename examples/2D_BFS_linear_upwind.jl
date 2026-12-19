using XCALibre
# using CUDA # uncomment to run on an NVIDIA GPU

# Laminar backward-facing step with second-order upwind convection for U: `LinearUpwind` uses the
# upwind-cell gradient (limited with `CellBased`); `Limited(LinearUpwind())` also bounds the face value.
grids_dir = pkgdir(XCALibre, "examples/0_GRIDS")
mesh_file = joinpath(grids_dir, "backwardFacingStep_10mm.unv")
mesh = UNV2D_mesh(mesh_file, scale=0.001)

backend = CPU(); workgroup = AutoTune()
# backend = CUDABackend(); workgroup = 32

mesh_dev = adapt(backend, mesh)

velocity = [1.5, 0.0, 0.0]
nu = 1e-3

model = Physics(
    time = Steady(),
    flow = Incompressible(), material = Newtonian(nu = nu),
    domain = mesh_dev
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
            Wall(:wall),
            Symmetry(:top)
        ]
    )

schemes = (
    U = Schemes(divergence=LinearUpwind(), limiter=CellBased()), # or Limited(LinearUpwind())
    # U = Schemes(divergence=LinearUpwind(), limiter=Venkatakrishnan(5.0)), # smooth limiter
    p = Schemes()
)

solvers = (
    U = SolverSetup(
        solver      = Bicgstab(),
        preconditioner = Jacobi(),
        convergence = 1e-7,
        relax       = 0.8,
        rtol = 1e-2
    ),
    p = SolverSetup(
        solver      = Cg(),
        preconditioner = Jacobi(),
        convergence = 1e-7,
        relax       = 0.2,
        rtol = 1e-3
    )
)

runtime = Runtime(iterations=2000)

config = Configuration(
    solvers=solvers, schemes=schemes, boundaries=BCs, initial = (U = velocity, p = 0.0))


sim = run!(Simulation(model, config; runtime = runtime, output = Output(every = Iterations(2000)), workgroup = workgroup))

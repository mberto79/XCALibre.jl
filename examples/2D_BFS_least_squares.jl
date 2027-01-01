using XCALibre
# using CUDA # uncomment to run on an NVIDIA GPU

# Laminar backward-facing step with least-squares gradients (`LeastSquares`, inverse-distance weighted), exact for linear fields on skewed meshes.
grids_dir = pkgdir(XCALibre, "examples/0_GRIDS")
mesh_file = joinpath(grids_dir, "backwardFacingStep_10mm.unv")
mesh = UNV2D_mesh(mesh_file, scale=0.001)

backend = CPU(); workgroup = AutoTune()
# backend = CUDABackend(); workgroup = 32

mesh_dev = adapt(backend, mesh)

velocity = [1.5, 0.0, 0.0]
nu = 1e-3

model = Physics(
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
    U = Schemes(divergence=LUST(), gradient=LeastSquares()),
    p = Schemes(gradient=LeastSquares())
)

solvers = (
    U = SolverSetup(
        relax       = 0.8,
        rtol = 1e-2
    ),
    p = SolverSetup(
        relax       = 0.2,
        rtol = 1e-3
    )
)

time = Steady(iterations=1000)

config = Configuration(
    solvers=solvers, schemes=schemes, boundaries=BCs, initial = (U = velocity, p = 0.0))


sim = run!(Simulation(model, config; time = time, output = Output(every = Iterations(1000)), workgroup = workgroup))

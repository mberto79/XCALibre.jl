using XCALibre

grids_dir = pkgdir(XCALibre, "examples/0_GRIDS")
grid = "3d_streamtube_1.0x0.1x0.1_0.08mm.unv"
mesh_file = joinpath(grids_dir, grid)
mesh = UNV3D_mesh(mesh_file, scale=1.0)

backend = CPU(); workgroup = 1024
mesh_dev = adapt(backend, mesh)

velocity = [1.0, 0.0, 0.0]
nu = 1e-3

model = Physics(
    flow = Incompressible(), material = Newtonian(nu=nu),
    domain = mesh_dev
    )

sides = [:top, :bottom, :side1, :side2]

BCs = (
        U = [
            Dirichlet(:inlet, velocity),
            Zerogradient(:outlet),
            Slip.(sides)...
        ],
        p = [
            Zerogradient(:inlet),
            Dirichlet(:outlet, 0.0),
            Slip.(sides)...
        ]
    )

schemes = (
    U = Schemes(divergence=Upwind()),
    p = Schemes(gradient=Gauss())
)

solvers = (
    U = SolverSetup(
        relax = 0.7
    ),
    p = SolverSetup(
        relax = 0.3
    )
)

time = Steady(iterations=100)

# Start from a divergence-free potential-flow field (from rest by default; from_rest=false
# projects the initial guess). The potential boundary conditions are inferred from those of p.
config = Configuration(
    solvers=solvers, schemes=schemes, boundaries=BCs, initial = (U = PotentialFlow(ncorrectors=5), p = 0.0))

sim = run!(Simulation(model, config; time = time, output = Output(every = Iterations(100)), workgroup = workgroup))

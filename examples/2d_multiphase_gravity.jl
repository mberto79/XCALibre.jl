using XCALibre

scaling = 0.001

grids_dir = pkgdir(XCALibre, "examples/0_GRIDS")
grid = "quad40.unv"
mesh_file = joinpath(grids_dir, grid)
mesh = UNV2D_mesh(mesh_file, scale=scaling)

backend = CPU(); workgroup = AutoTune()
mesh_dev = adapt(backend, mesh)

noSlipVelocity = [0.0, 0.0, 0.0]

gravity = [0.0, -9.81, 0.0]

model = Physics(
    flow = VOF(gravity=gravity),
    material = TwoPhaseMixture(tracked=:phase1, sigma=0.072,
        phase1 = Newtonian(rho=1000.0, mu=1.0e-3),
        phase2 = Newtonian(rho=1.2,    mu=1.8e-5)),
    domain = mesh_dev
    )

operating_pressure = 0.0

BCs = (
        U = [
            Wall(:inlet, noSlipVelocity),
            Wall(:outlet, noSlipVelocity),
            Zerogradient(:top),
            Wall(:bottom, noSlipVelocity),
        ],
        p_rgh = [
            Zerogradient(:inlet),
            Zerogradient(:outlet),
            Zerogradient(:bottom),
            Dirichlet(:top, 0.0),
        ],
        alpha = [
            Zerogradient(:inlet),
            Zerogradient(:outlet),
            Zerogradient(:bottom),
            Zerogradient(:top),
        ]
    )

schemes = (
    U =     Schemes(divergence=Upwind(), laplacian=Corrected()),
    p =     Schemes(gradient=Gauss(),    laplacian=Corrected()),
    p_rgh = Schemes(gradient=Gauss(),    laplacian=Corrected()),
    alpha = Schemes(divergence=Upwind(), laplacian=Corrected()),
)

solvers = (
    U = SolverSetup(
        rtol        = 0.0,
        atol        = 1.0e-5
    ),
    p_rgh = SolverSetup(
        rtol        = 0.0,
        atol        = 1.0e-5
    ),
    alpha = SolverSetup(
        rtol        = 0.0,
        atol        = 1.0e-5
    )
)

time = Transient(dt=1.0e-4, iterations=4000)
# Water column: bottom-left corner up to (0.3, 0.4) m
water = Box([0.0, 0.0, -0.5], [0.3, 0.4, 0.5]; inside=1.0)
config  = Configuration(algorithm=VOFPISO(cAlpha=1.0), solvers=solvers, schemes=schemes, boundaries=BCs,
    initial = (p = operating_pressure, U = noSlipVelocity, alpha = water))

GC.gc()

sim = run!(Simulation(model, config; time = time, output = Output(every = Iterations(500)), workgroup = workgroup))
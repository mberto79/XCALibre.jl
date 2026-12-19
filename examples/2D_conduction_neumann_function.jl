using XCALibre

# Steady heat conduction in a 2D plate with a temperature gradient prescribed along one wall by a
# user function: NeumannFunction takes g(coords, time, index) = ∇T⋅n (outward normal)

grids_dir = pkgdir(XCALibre, "examples/0_GRIDS")
mesh_file = joinpath(grids_dir, "laplace_2d_mesh.unv")
mesh = UNV2D_mesh(mesh_file, scale=0.001)

backend = CPU(); workgroup = 1024
mesh_dev = adapt(backend, mesh)

model = Physics(
    time = Steady(),
    material = ConductingSolid(kappa =10.0, rho = 1.0, cp = 1.0),
    energy = Conduction(),
    domain = mesh_dev
)

# heat leaves through the right wall, most strongly at mid-height
H = maximum(c -> c[2], mesh.cells.centre)
right_wall_gradient(x, t, i) = -50.0*sin(pi*x[2]/H)

BCs = (
        T = [
            Dirichlet(:left_wall, 0.0),
            NeumannFunction(:right_wall, right_wall_gradient),
            Dirichlet(:bottom_wall, 1.0),
            Zerogradient(:upper_wall)
        ],
    )

solvers = (T = SolverSetup(
    solver         = Cg(),
    preconditioner = Jacobi(),
    convergence    = 1e-8,
    relax          = 0.8,
    rtol           = 1e-4,
    atol           = 1e-5
),)

schemes = (T = Schemes(laplacian = Corrected()),)

runtime = Runtime(iterations=20)

config = Configuration(
    solvers=solvers, schemes=schemes, boundaries=BCs)

GC.gc(true)
sim = run!(Simulation(model, config; runtime = runtime, output = Output(every = Iterations(20)), workgroup = workgroup))

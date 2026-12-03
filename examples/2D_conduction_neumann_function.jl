using XCALibre

# Steady heat conduction in a 2D plate with a temperature gradient prescribed along one wall by a
# user function: NeumannFunction takes g(coords, time, index) = ∇T⋅n (outward normal)

grids_dir = pkgdir(XCALibre, "examples/0_GRIDS")
mesh_file = joinpath(grids_dir, "laplace_2d_mesh.unv")
mesh = UNV2D_mesh(mesh_file, scale=0.001)

backend = CPU(); workgroup = 1024; activate_multithread(backend)
hardware = Hardware(backend=backend, workgroup=workgroup)
mesh_dev = adapt(backend, mesh)

model = Physics(
    time = Steady(),
    solid = Solid{Uniform}(k=10.0),
    energy = Energy{Conduction}(),
    domain = mesh_dev
)

# heat leaves through the right wall, most strongly at mid-height
H = maximum(c -> c[2], mesh.cells.centre)
right_wall_gradient(x, t, i) = -50.0*sin(pi*x[2]/H)

BCs = assign(
    region = mesh_dev,
    (
        T = [
            Dirichlet(:left_wall, 0.0),
            NeumannFunction(:right_wall, right_wall_gradient),
            Dirichlet(:bottom_wall, 1.0),
            Zerogradient(:upper_wall)
        ],
    )
)

solvers = SolverSetup(
    solver         = Cg(),
    preconditioner = Jacobi(),
    convergence    = 1e-8,
    relax          = 0.8,
    rtol           = 1e-4,
    atol           = 1e-5
)

schemes = Schemes(laplacian = Linear)

runtime = Runtime(iterations=20, write_interval=20, time_step=1)

config = Configuration(
    solvers=solvers, schemes=schemes, runtime=runtime, hardware=hardware, boundaries=BCs)

GC.gc(true)
residuals = run!(model, config)

using XCALibre


grids_dir = pkgdir(XCALibre, "examples/0_GRIDS")

# grid = "finer_mesh_laplace.unv"
grid = "laplace_2d_mesh.unv"
# grid = "laplace_unit_3by3.unv"

mesh_file = joinpath(grids_dir, grid)

# mesh = UNV2D_mesh(mesh_file, scale=0.001)
mesh = UNV2D_mesh(mesh_file)
@test typeof(mesh) <: Mesh2

# backend = CPU(); workgroup = 1024; activate_multithread(backend)
backend = CPU(); workgroup = 1024


mesh_dev = adapt(backend, mesh)


model = Physics(
    time = Steady(),
    material = ConductingSolid(kappa =10.0, rho = 1.0, cp = 1.0),
    energy = Conduction(),
    domain = mesh_dev
    )


left_wall_temp = 10.0       # 0.0
bottom_wall_temp = 20.0     # 1.0

BCs = (
        T = [     
            Dirichlet(:left_wall, left_wall_temp),
            Zerogradient(:right_wall),
            Dirichlet(:bottom_wall, bottom_wall_temp),
            Zerogradient(:upper_wall)
        ],
    )



solvers = (T = SolverSetup(
    solver      = Cg(), # Bicgstab(), Gmres()
    preconditioner = Jacobi(), # Jacobi(), #NormDiagonal(), # DILU()
    convergence = 1e-8,
    relax       = 0.8,
    rtol = 1e-4,
    atol = 1e-5
),)

schemes = (T = Schemes(laplacian = Corrected()),)


runtime = Runtime(
    iterations=10)

config = Configuration(
    solvers=solvers, schemes=schemes, boundaries=BCs, initial = (T = 100.0,))

GC.gc(true)


sim = run!(Simulation(model, config; runtime = runtime, output = Output(every = Iterations(10)), workgroup = workgroup)) # keeps the default progress bar for the on/off comparison below

wall_L = surface_average(sim, :T, :left_wall)
wall_R = surface_average(sim, :T, :right_wall)
wall_B = surface_average(sim, :T, :bottom_wall)
wall_U = surface_average(sim, :T, :upper_wall)

diagonal_temp = (left_wall_temp + bottom_wall_temp) / 2.0 # const temperature at diagonal cells
cold_average = (left_wall_temp + diagonal_temp) / 2.0 # hottest cell is at the diagonal edge, coldest cell is the cold wall edge
warm_average = (bottom_wall_temp + diagonal_temp) / 2.0 # coldest cell is at the diagonal edge, hottest cell is the hot wall edge


tolerance = diagonal_temp / 10.0

@test wall_R ≈ warm_average atol=tolerance
@test wall_U ≈ cold_average atol=tolerance
@test all(min(left_wall_temp, bottom_wall_temp) - 1e-6 .<= sim[:T].values .<= max(left_wall_temp, bottom_wall_temp) + 1e-6) # maximum principle
# progress output changes nothing but the display
quiet = run!(Simulation(model, config; runtime = runtime, output = Output(every = Iterations(10)), workgroup = workgroup,
    progress = false, overwrite = true))
@test quiet.log.T.initial_residual == sim.log.T.initial_residual && quiet[:T].values == sim[:T].values

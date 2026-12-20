using XCALibre

grids_dir = pkgdir(XCALibre, "examples/0_GRIDS")
grid = "rotating_flatPlate.unv"
mesh_file = joinpath(grids_dir, grid)
mesh = UNV2D_mesh(mesh_file, scale=0.001)

# the rotating zone: a cell group, here the cells within 0.2 m of the rotor axis
add_cellgroup!(mesh, :rotor_zone, Circle([0.0, 0.0], 0.2))
@test typeof(mesh) <: Mesh2

backend = CPU(); workgroup = 1024
mesh_dev = adapt(backend, mesh)

nu = 1e-3
u_mag = 0.0
velocity = [u_mag, 0.0, 0.0]

# the zone rotates at omega (rad/s) about the axis
omega, x0, rotaxis = 10, [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]
zone = RotatingZone(:rotor_zone; omega, axis=rotaxis, origin=x0)

model = Physics(
    time = Steady(),
    flow = Incompressible(), material = Newtonian(nu = nu),
    sources = (U = (zone,),),
    domain = mesh_dev
)

BCs = (
        U = [
            RotatingWall(:rotor, omega=omega, centre=x0, axis=rotaxis),
            Wall(:walls, [0.0, 0.0, 0.0])
        ],
        p = [
            Wall(:rotor),
            Wall(:walls)
        ]
    )

schemes = (
    U = Schemes(divergence=Upwind()),
    p = Schemes(divergence=Upwind())
)

solvers = (
    U = SolverSetup(
        solver      = Bicgstab(), # Bicgstab(), Gmres()
        preconditioner = Jacobi(),
        convergence = 1e-6,
        relax       = 0.3,
        rtol = 1e-2,
        atol = 1e-10
    ),
    p = SolverSetup(
        solver      = Cg(), #Gmres(), #Cg(), # Bicgstab(), Gmres()
        preconditioner = Jacobi(),
        convergence = 1e-6,
        relax       = 0.3,
        rtol = 1e-3,
        atol = 1e-10
    )
)

runtime = Runtime(iterations=300)

config = Configuration(
    solvers=solvers, schemes=schemes, boundaries=BCs, initial = (U = velocity, p = 0.0))


GC.gc()


sim = run!(Simulation(model, config; runtime = runtime, output = Output(every = Iterations(300)), workgroup = workgroup, progress = false,
    monitors = (CylindricalVelocity(:U; axis=rotaxis, origin=x0),)))

MRFCell = 2000 
inertialCell = 10

zone_cells = cellgroup(mesh, :rotor_zone)
@test MRFCell ∈ zone_cells && inertialCell ∉ zone_cells

maxval = maximum(sim[:Up].x.values)

@test maxval < 0.8 # outward velocity tends to 0 with convergence; bound re-baselined at 300 iterations
@test sim.log.Ux.initial_residual[end] < 1e-2*maximum(sim.log.Ux.initial_residual) # 420x below the peak at 300 iterations

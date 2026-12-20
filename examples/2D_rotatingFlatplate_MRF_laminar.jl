using XCALibre

grids_dir = pkgdir(XCALibre, "examples/0_GRIDS")
grid = "rotating_flatPlate.unv"
mesh_file = joinpath(grids_dir, grid)
mesh = UNV2D_mesh(mesh_file, scale=0.001)

# the rotating zone: a cell group, here the cells within 0.2 m of the rotor axis
add_cellgroup!(mesh, :rotor_zone, Circle([0.0, 0.0], 0.2))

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

runtime = Runtime(iterations=500)

config = Configuration(
    solvers=solvers, schemes=schemes, boundaries=BCs, initial = (U = velocity, p = 0.0))


GC.gc()


sim = run!(Simulation(model, config; runtime = runtime, output = Output(every = Iterations(500)), workgroup = workgroup,
    monitors = (CylindricalVelocity(:U; axis=rotaxis, origin=x0),))) # Up: radial, tangential and axial velocity
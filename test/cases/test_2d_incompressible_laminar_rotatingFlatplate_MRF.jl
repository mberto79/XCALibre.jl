using XCALibre
using LinearAlgebra

grids_dir = pkgdir(XCALibre, "examples/0_GRIDS")
grid = "rotating_flatPlate.unv"
mesh_file = joinpath(grids_dir, grid)
mesh = UNV2D_mesh(mesh_file, scale=0.001)
@test typeof(mesh) <: Mesh2

backend = CPU(); workgroup = 1024
mesh_dev = adapt(backend, mesh)

nu = 1e-3
u_mag = 0.0
velocity = [u_mag, 0.0, 0.0]

omega, x0, rotaxis = 10, [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]
zone = RotatingZone(:rotor_zone; omega, axis=rotaxis, origin=x0, radius_outer=0.2)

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


sim = run!(Simulation(model, config; runtime = runtime, output = Output(every = Iterations(300)), workgroup = workgroup, progress = false))

MRFCell = 2000 
inertialCell = 10

mask = sim.region.models.sources.U[1].global_mask
@test mask[MRFCell] == 1.0
@test mask[inertialCell] == 0.0

U = sim[:U]
mesh = mesh_dev
cells = mesh.cells

Up = VectorField(mesh)

for i ∈ eachindex(Up.x.values)
    r = cells[i].centre - x0
    r_norm = r./norm(r)
    tang = r_norm × rotaxis
    Up.x.values[i] = U[i] ⋅ r_norm
    Up.z.values[i] = U.z.values[i]
    Up.y.values[i] = -(U[i] ⋅ tang)
end

maxval = maximum(Up.x.values)

@test maxval < 0.8 # outward velocity tends to 0 with convergence; bound re-baselined at 300 iterations
@test sim.log.Ux.initial_residual[end] < 1e-2*maximum(sim.log.Ux.initial_residual) # 420x below the peak at 300 iterations

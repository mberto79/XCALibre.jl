using XCALibre
# using CUDA

grids_dir = pkgdir(XCALibre, "examples/0_GRIDS")
# grid = "cascade_3D_periodic_2p5mm.unv"
grid = "cascade_3D_periodic_4mm.unv"

mesh_file = joinpath(grids_dir, grid)
mesh = UNV3D_mesh(mesh_file, scale=0.001)
@test typeof(mesh) <: Mesh3

# backend = CUDABackend() # Uncomment this if using GPU
backend = CPU() # Uncomment this if using CPU
workgroup = workgroupsize(mesh)
periodic = (Periodic(:top, :bottom),)
mesh_dev = adapt(backend, mesh)

velocity = [0.25, 0.0, 0.0]
nu = 1e-3
Re = velocity[1]*0.1/nu

model = Physics(
    time = Steady(),
    flow = Incompressible(), material = Newtonian(nu=nu),
    domain = mesh_dev # mesh_dev  # use mesh_dev for GPU backend
    )

BCs = (
        U = [
            Dirichlet(:inlet, velocity),
            Extrapolated(:outlet),
            Wall(:plate, [0.0, 0.0, 0.0]),
            Extrapolated(:side1),
            Extrapolated(:side2),
            periodic...
        ],
        p = [
            Extrapolated(:inlet),
            Dirichlet(:outlet, 0.0),
            Extrapolated(:plate),
            Extrapolated(:side1),
            Extrapolated(:side2),
            periodic...
        ]
    )

schemes = (
    U = Schemes(divergence=Linear(), gradient=Midpoint()),
    p = Schemes(gradient=Midpoint())
)

solvers = (
    U = SolverSetup(
        solver      = Bicgstab(), #Cg(), # Bicgstab(), Gmres(), #Cg()
        preconditioner = Jacobi(),
        convergence = 1e-7,
        relax       = 0.8,
        rtol = 1e-1
    ),
    p = SolverSetup(
        solver      = Cg(), #Gmres(), #Cg(), # Bicgstab(), Gmres()
        preconditioner = Jacobi(),
        convergence = 1e-7,
        relax       = 0.2,
        rtol = 1e-2
    )
)

runtime = Runtime(
    iterations=30)

# hardware = Hardware(backend=CUDABackend(), workgroup=32)
# hardware = Hardware(backend=ROCBackend(), workgroup=32)

config = Configuration(
    solvers=solvers, schemes=schemes, boundaries=BCs, initial = (U = velocity, p = 0.0))

GC.gc(true)


sim = run!(Simulation(model, config; runtime = runtime, output = Output(every = Iterations(30)), workgroup = workgroup, progress = false))

# test periodic boundaries agree (velocity)
top = surface_average(sim, :U, :top)
bottom = surface_average(sim, :U, :bottom)

@test top ≈ bottom

# test periodic boundaries agree (pressure)
top = surface_average(sim, :p, :top)
bottom = surface_average(sim, :p, :bottom)

@test top ≈ bottom




# periodic connectivity keeps an Int32 mesh's equation matrix at Int32
mesh32 = UNV3D_mesh(mesh_file, scale=0.001, integer_type=Int32)
periodic32 = XCALibre.Discretise.periodic_pair(Periodic(:top, :bottom), mesh32)
BCs32 = XCALibre.Discretise.bind_patches((p = [Extrapolated(:inlet), Dirichlet(:outlet, 0.0), Extrapolated(:plate),
    Extrapolated(:side1), Extrapolated(:side2), periodic32...],), mesh32)
eq32 = XCALibre.ModelFramework.ScalarEquation(mesh32, BCs32.p)
@test eltype(XCALibre.Solve._colval(eq32.A)) == Int32
@test eltype(periodic32[1].value.face_map) == Int32

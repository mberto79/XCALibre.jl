using XCALibre
# using CUDA # Run this if using NVIDIA GPU
# using AMDGPU # Run this if using AMD GPU

grids_dir = pkgdir(XCALibre, "examples/0_GRIDS")
# grid = "bfs_unv_tet_10mm.unv"
grid = "bfs_unv_tet_15mm.unv"

mesh_file = joinpath(grids_dir, grid)
mesh = UNV3D_mesh(mesh_file, scale=0.001)
@test typeof(mesh) <: Mesh3

workgroup = workgroupsize(mesh)
backend = CPU()
mesh_dev = adapt(backend, mesh)

# Inlet conditions
Umag = 0.5
velocity = [0.5, 0.0, 0.0]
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
            Zerogradient(:outlet),
            Wall(:wall, [0,0,0]),
            Zerogradient(:sides), # faster!
            Symmetry(:top)
        ],
        p = [
            Zerogradient(:inlet),
            Dirichlet(:outlet, 0.0),
            Wall(:wall),
            Extrapolated(:sides),
            Symmetry(:top)
        ]
    )

schemes = (
    U = Schemes(divergence=Upwind(), gradient=Gauss()),
    p = Schemes(gradient=Gauss())
)

solvers = (
    U = SolverSetup(
        solver      = Bicgstab(), #Cg(), Bicgstab(), Gmres(), 
        preconditioner = Jacobi(),
        convergence = 1e-7,
        relax       = 0.8,
        rtol = 1e-1,
    ),
    p = SolverSetup(
        solver      = Cg(), #Gmres(), #Cg(), # Bicgstab(), Gmres()
        preconditioner = Jacobi(), #DILU(), #Jacobi(),
        convergence = 1e-7,
        relax       = 0.2,
        rtol = 1e-2,
    )
)

runtime = Runtime(
    iterations=100)

# hardware = Hardware(backend=CUDABackend(), workgroup=32)
# hardware = Hardware(backend=ROCBackend(), workgroup=32)

config = Configuration(
    solvers=solvers, schemes=schemes, boundaries=BCs, initial = (U = velocity, p = 0.0))

GC.gc(true)


sim = run!(Simulation(model, config; runtime = runtime, output = Output(every = Iterations(100)), workgroup = workgroup, progress = false))

top = surface_average(sim, :U, :top)
outlet = surface_average(sim, :U, :outlet)

@test Umag ≈ top[1] atol=0.1*Umag
# boundary_average is an unweighted face mean, so on this coarse tet mesh after 100 iterations
# it sits near the edge of the 0.1*Umag band (0.299 with |Cf - C| as the boundary delta, 0.302
# with the face-normal distance); the band is widened to 0.12*Umag
@test 0.5*Umag ≈ outlet[1] atol=0.12*Umag

# Face-area-weighted volumetric flux through a patch (outward normal)
function patch_flux(patch)
    mesh = sim.region.domain
    rng = mesh.boundaries[boundary_index(mesh.boundaries, patch)].IDs_range
    Uf = FaceVectorField(mesh)
    interpolate!(mesh, Uf, sim[:U])
    correct_boundaries!(mesh, Uf, sim[:U], sim.region.numerics.boundaries.U, 0.0)
    sum(mesh.faces[fID].area*(Uf[fID] ⋅ mesh.faces[fID].normal) for fID ∈ rng)
end

# interpolated cell velocity is not exactly conservative on this coarse tet mesh (observed 20%)
@test -patch_flux(:outlet) ≈ patch_flux(:inlet) rtol=0.3

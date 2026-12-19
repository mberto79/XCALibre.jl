using XCALibre
# using CUDA # Run this if using NVIDIA GPU
# using AMDGPU # Run this if using AMD GPU

# backwardFacingStep_2mm, backwardFacingStep_10mm
grids_dir = pkgdir(XCALibre, "examples/0_GRIDS")
grid = "flatplate_2D_highRe.unv"

mesh_file = joinpath(grids_dir, grid)
mesh = UNV2D_mesh(mesh_file, scale=0.001)
@test typeof(mesh) <: Mesh2

workgroup = workgroupsize(mesh)
backend = CPU()
mesh_dev = adapt(backend, mesh)

# Inlet conditions
Umag = 10
L = 1
velocity = [Umag, 0.0, 0.0]
nu = 1e-5
Re = velocity[1]*1/nu
k_inlet = 0.375
ω_inlet = 1000

model = Physics(
    time = Steady(),
    flow = Incompressible(), material = Newtonian(nu=nu),
    turbulence = KOmega(),
    domain = mesh_dev # mesh_dev  # use mesh_dev for GPU backend
    )

BCs = (
        U = [    
            Dirichlet(:inlet, velocity),
            Extrapolated(:outlet),
            Wall(:wall, [0.0, 0.0, 0.0]),
            Extrapolated(:top)
        ],
        p = [
            Extrapolated(:inlet),
            Dirichlet(:outlet, 0.0),
            Extrapolated(:wall),
            Extrapolated(:top)
        ], 
        k = [
            Dirichlet(:inlet, k_inlet),
            Extrapolated(:outlet),
            KWallFunction(:wall),
            Extrapolated(:top)
        ],
        omega = [
            Dirichlet(:inlet, ω_inlet),
            Extrapolated(:outlet),
            OmegaWallFunction(:wall),
            Extrapolated(:top)
        ],
        nut = [
            Extrapolated(:inlet),
            Extrapolated(:outlet),
            NutWallFunction(:wall), 
            Extrapolated(:top)
        ]
    )

solvers = (
    U = SolverSetup(
        solver      = Bicgstab(), # Bicgstab(), Gmres()
        preconditioner = Jacobi(), 
        convergence = 1e-7,
        relax       = 0.7,
        rtol = 1e-1
    ),
    p = SolverSetup(
        solver      = Cg(), # Bicgstab(), Gmres()
        preconditioner = Jacobi(),
        convergence = 1e-7,
        relax       = 0.3,
        rtol = 1e-2
    ),
    k = SolverSetup(
        solver      = Bicgstab(), # Bicgstab(), Gmres()
        preconditioner = Jacobi(), 
        convergence = 1e-7,
        relax       = 0.3,
        rtol = 1e-1
    ),
    omega = SolverSetup(
        solver      = Bicgstab(), # Bicgstab(), Gmres()
        preconditioner = Jacobi(), 
        convergence = 1e-7,
        relax       = 0.3,
        rtol = 1e-1
    )
)

runtime = Runtime(iterations=50)

# hardware = Hardware(backend=CUDABackend(), workgroup=32)
# hardware = Hardware(backend=ROCBackend(), workgroup=32)

for grad_limiter ∈ [NoLimiter(), FaceBased(), MFaceBased()]
    
    local schemes = (
        U = Schemes(divergence=Upwind(), limiter=grad_limiter),
        p = Schemes(divergence=Upwind(), limiter=grad_limiter),
        k = Schemes(divergence=Upwind()),
        omega = Schemes(divergence=Upwind())
    )

    local config = Configuration(
        solvers=solvers, schemes=schemes, boundaries=BCs, initial = (U = velocity, p = 0.0, k = k_inlet, omega = ω_inlet, nut = k_inlet/ω_inlet))

    GC.gc()


    local sim = run!(Simulation(model, config; runtime = runtime, output = Output(every = Iterations(50)), workgroup = workgroup, overwrite = true, progress = false))

    local outlet = surface_average(sim, :U, :outlet)

    @test Umag ≈ outlet[1] atol =0.1*Umag
    @test all(>(0), sim[:k].values)
    @test all(>(0), sim[:omega].values)
    @test all(>(0), sim[:nut].values)
    @test all(>(0), sim[:nutf].values[get_boundaries(mesh.boundaries)[boundary_index(mesh.boundaries, :wall)].IDs_range])
    Cf_sim = forces(sim, :wall).viscous[1]/(0.5*Umag^2)
    @test Cf_sim ≈ 0.074/(Umag*1/nu)^(1/5) rtol=0.5
end
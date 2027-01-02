# using Plots
using XCALibre
# using CUDA # Run this if using NVIDIA GPU
# using AMDGPU # Run this if using AMD GPU

grids_dir = pkgdir(XCALibre, "examples/0_GRIDS")
grid = "cylinder_d10mm_25mm.unv"

mesh_file = joinpath(grids_dir, grid)
mesh = UNV2D_mesh(mesh_file, scale=0.001)
@test typeof(mesh) <: Mesh2

workgroup = workgroupsize(mesh)
backend = CPU()
mesh_dev = adapt(backend, mesh)

# Inlet conditions
Umag = 0.5
velocity = [Umag, 0.0, 0.0]
noSlip = [0.0, 0.0, 0.0]
nu = 1e-4
Re = (0.2*velocity[1])/nu
gamma = 1.4
cp = 1005.0
R = 287.0
temp = 300.0
pressure = 100000
Pr = 0.7

model = Physics(
    time = Transient(),
    flow = WeaklyCompressible(), material = IdealGas(nu=nu, cp=cp, gamma=gamma, kappa = PrandtlNumber(Pr)),
    energy = SensibleEnthalpy(Tref=288.15),
    domain = mesh_dev # mesh_dev  # use mesh_dev for GPU backend
    )

BCs = (
        U = [
            Dirichlet(:inlet, velocity),
            Extrapolated(:outlet),
            Wall(:cylinder, noSlip),
            Symmetry(:bottom),
            Symmetry(:top)
        ],
        p = [
            Extrapolated(:inlet),
            Dirichlet(:outlet, pressure),
            Wall(:cylinder),
            Symmetry(:bottom),
            Symmetry(:top)
        ],
        he = [
            FixedTemperature(:inlet, 300.0),
            Extrapolated(:outlet),
            FixedTemperature(:cylinder, 330.0),
            Symmetry(:bottom),
            Symmetry(:top)
        ]
    )

solvers = (
    U = SolverSetup(
        solver      = Bicgstab(), # Bicgstab(), Gmres()
        preconditioner = Jacobi(),
        convergence = 1e-7,
        relax       = 1,
        rtol = 1e-4
            
        ),
    p = SolverSetup(
        solver      = Cg(), # Bicgstab(), Gmres()
        preconditioner = Jacobi(),
        convergence = 1e-7,
        relax       = 1, # a relaxed PISO corrector with the lagged non-orthogonal correction diverges here
        limit = (1000, 1000000),
        rtol = 1e-4
    ),
    he = SolverSetup(
        solver      = Bicgstab(), # Bicgstab(), Gmres()
        preconditioner = Jacobi(),
        convergence = 1e-7,
        relax       = 1,
        rtol = 1e-4
    )
)

schemes = (
    rho = Schemes(),
    U = Schemes(divergence=Upwind(), gradient=Midpoint()),
    p = Schemes(gradient=Midpoint()),
    he = Schemes(divergence=Upwind(), gradient=Midpoint())
)

runtime = Runtime(iterations=30, dt=0.01)

# backend = CUDABackend(); workgroup = 32
# backend = ROCBackend(); workgroup = 32

config = Configuration(
    solvers=solvers, schemes=schemes, boundaries=BCs, initial = (U = velocity, p = pressure, T = temp, rho = pressure/(R*temp)), time = Euler())

GC.gc(true)


sim = run!(Simulation(model, config; runtime = runtime, output = Output(every = Iterations(30)), workgroup = workgroup, progress = false))

inlet = surface_average(sim, :U, :inlet)
outlet = surface_average(sim, :U, :outlet)
top = surface_average(sim, :U, :top)
bottom = surface_average(sim, :U, :bottom)

@test Umag ≈ inlet[1]
@test Umag ≈ outlet[1] atol = 0.1*Umag
@test Umag ≈ top[1] atol = 0.1*Umag
@test top[1] ≈ bottom[1] atol = 0.1*Umag

T = sim[:T].values
@test minimum(T) > 300.0 - 1.0
@test maximum(T) < 330.0 + 1.0
@test maximum(T) > 300.0 + 1.0

rho = sim[:rho].values
p = sim[:p].values
@test rho ≈ p ./ (cp*(1 - 1/gamma) .* T) rtol=2e-4 # T is solved after ρ and p: the lag of one outer pass

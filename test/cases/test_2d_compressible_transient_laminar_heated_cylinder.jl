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
    fluid = Fluid{WeaklyCompressible}(nu=nu, cp=cp, gamma=gamma, Pr=Pr),
    turbulence = RANS{Laminar}(),
    energy = Energy{SensibleEnthalpy}(Tref=288.15),
    domain = mesh_dev # mesh_dev  # use mesh_dev for GPU backend
    )

BCs = assign(
    region=mesh,
    (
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
            FixedTemperature(:inlet, T=300.0, Enthalpy(cp=cp, Tref=288.15)),
            Extrapolated(:outlet),
            FixedTemperature(:cylinder, T=330.0, Enthalpy(cp=cp, Tref=288.15)),
            Symmetry(:bottom),
            Symmetry(:top)
        ]
    )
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
    rho = Schemes(time=Euler),
    U = Schemes(divergence=Upwind, gradient=Midpoint, time=Euler),
    p = Schemes(gradient=Midpoint, time=Euler),
    he = Schemes(divergence=Upwind, gradient=Midpoint, time=Euler)
)

runtime = Runtime(iterations=30, write_interval=30, time_step=0.01)

hardware = Hardware(backend=backend, workgroup=workgroup)
# hardware = Hardware(backend=CUDABackend(), workgroup=32)
# hardware = Hardware(backend=ROCBackend(), workgroup=32)

config = Configuration(
    solvers=solvers, schemes=schemes, runtime=runtime, hardware=hardware, boundaries=BCs)

GC.gc(true)

@test initialise!(model.momentum.U, velocity) === nothing
@test initialise!(model.momentum.p, pressure) === nothing
@test initialise!(model.energy.T, temp) === nothing
@test initialise!(model.fluid.rho, pressure/(R*temp)) === nothing

residuals = run!(model, config; progress=false)

inlet = boundary_average(:inlet, model.momentum.U, BCs.U, config)
outlet = boundary_average(:outlet, model.momentum.U, BCs.U, config)
top = boundary_average(:top, model.momentum.U, BCs.U, config)
bottom = boundary_average(:bottom, model.momentum.U, BCs.U, config)

@test Umag ≈ inlet[1]
@test Umag ≈ outlet[1] atol = 0.1*Umag
@test Umag ≈ top[1] atol = 0.1*Umag
@test top[1] ≈ bottom[1] atol = 0.1*Umag

T = model.energy.T.values
@test minimum(T) > 300.0 - 1.0
@test maximum(T) < 330.0 + 1.0
@test maximum(T) > 300.0 + 1.0

rho = model.fluid.rho.values
p = model.momentum.p.values
@test rho ≈ p ./ (cp*(1 - 1/gamma) .* T) rtol=1e-6

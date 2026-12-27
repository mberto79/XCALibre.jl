# using Plots
using XCALibre
# using CUDA # Run this if using NVIDIA GPU
# using AMDGPU # Run this if using AMD GPU

grids_dir = pkgdir(XCALibre, "examples/0_GRIDS")
grid = "cylinder_d10mm_5mm.unv"
# grid = "cylinder_d10mm_2mm.unv"
# grid = "cylinder_d10mm_10-7.5-2mm.unv"
mesh_file = joinpath(grids_dir, grid)
mesh = UNV2D_mesh(mesh_file, scale=0.001)

# backend = CUDABackend(); workgroup = 32
backend = CPU(); workgroup = 1024

mesh_dev = adapt(backend, mesh)

# Inlet conditions

velocity = [0.5, 0.0, 0.0]
noSlip = [0.0, 0.0, 0.0]
nu = 1e-4
Re = (0.2*velocity[1])/nu
gamma = 1.4
cp = 1005.0
temp = 300.0
pressure = 100000
Pr = 0.7

mu_ref = 1.8e-5
T_ref = 288.15
S = 110.4

model = Physics(
    flow = WeaklyCompressible(), material = IdealGas(
        mu = Sutherland(mu_ref=mu_ref, T_ref=T_ref, S=S),
        cp = cp,
        gamma = gamma,
        kappa = PrandtlNumber(Pr)
        ),
    energy = SensibleEnthalpy(Tref=288.15),
    domain = mesh_dev
    )

BCs = (
        U = [
            Dirichlet(:inlet, velocity),
            Zerogradient(:outlet),
            Wall(:cylinder, noSlip),
            Symmetry(:bottom, 0.0),
            Symmetry(:top, 0.0)
        ],
        p = [
            Zerogradient(:inlet),
            Dirichlet(:outlet, pressure),
            Wall(:cylinder, 0.0),
            Zerogradient(:bottom),
            Zerogradient(:top)
        ],
        T = [
            Dirichlet(:inlet, 300.0),
            Zerogradient(:outlet),
            Dirichlet(:cylinder, 330.0),
            Zerogradient(:bottom),
            Zerogradient(:top)
        ]
    )

solvers = (
    U = SolverSetup(
        relax       = 0.8,
        rtol = 1e-1,
    ),
    p = SolverSetup(
        solver      = Cg(),
        relax       = 0.2,
        rtol = 1e-2
    ),
    T = SolverSetup(
        solver      = Bicgstab(),
        relax       = 0.8,
        rtol = 1e-1
    )
)

schemes = (
    U = Schemes(divergence=LUST(), gradient=Gauss()),
    p = Schemes(divergence=LUST(), gradient=Gauss()),
    T = Schemes(divergence=LUST(), gradient=Gauss())
)

time = Steady(iterations=500)

config = Configuration(
    solvers=solvers, schemes=schemes, boundaries=BCs, initial = (U = velocity, p = pressure, T = temp), algorithm = CSIMPLE(ncorrectors = 2))

GC.gc(true)


sim = run!(Simulation(model, config; time = time, output = Output(every = Iterations(100)), workgroup = workgroup)); #, pref=0.0)

println("max T ", maximum(sim[:T].values), " min T ", minimum(sim[:T].values))

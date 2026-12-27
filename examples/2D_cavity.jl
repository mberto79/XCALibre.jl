# using Plots
using XCALibre
using CUDA

# quad and trig 40 and 100
grids_dir = pkgdir(XCALibre, "examples/0_GRIDS")
grid = "trig100.unv"
mesh_file = joinpath(grids_dir, grid)
mesh = UNV2D_mesh(mesh_file, scale=0.001)

backend = CUDABackend(); workgroup = 32
# backend = CPU(); workgroup = 1024

mesh_dev = adapt(backend, mesh)

velocity = [0.5, 0.0, 0.0]
noSlip = [0.0, 0.0, 0.0]
nu = 1e-3
Re = 1*velocity[1]/nu

model = Physics(
    flow = Incompressible(), material = Newtonian(nu = nu),
    domain = mesh_dev
    )

BCs = (
        U = [
            Wall(:top, velocity),
            Wall(:outlet, noSlip),
            Wall(:bottom, noSlip),
            Wall(:inlet, noSlip)
        ],
        p = [
            # alternative: Extrapolated on all four patches
            Extrapolated(:top),
            Wall(:inlet),
            Wall(:outlet),
            Wall(:bottom)
        ]
    )

schemes = (
    U = Schemes(gradient=Midpoint()),
    p = Schemes(gradient=Midpoint())
)


solvers = (
    U = SolverSetup(
        relax       = 0.8,
    ),
    p = SolverSetup(
        relax       = 0.2,
    )
)

time = Steady(iterations=1000)

config = Configuration(
    solvers=solvers, schemes=schemes, boundaries=BCs, initial = (U = [0, 0, 0], p = 0.0), algorithm = SIMPLE(pref = 0.0))

GC.gc()


sim = run!(Simulation(model, config; time = time, output = Output(every = Iterations(100)), workgroup = workgroup)) # 9.39k allocs

# plot(1:time.iterations, Rx, yscale=:log10)
# plot!(1:time.iterations, Ry, yscale=:log10)
# plot!(1:time.iterations, Rp, yscale=:log10)
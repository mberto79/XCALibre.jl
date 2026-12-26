using XCALibre
# using Adapt
using CUDA

grids_dir = pkgdir(XCALibre, "examples/0_GRIDS")
grid = "cascade_3D_periodic_2p5mm.unv"
# grid = "cascade_3D_periodic_4mm.unv"

mesh_file = joinpath(grids_dir, grid)
mesh = UNV3D_mesh(mesh_file, scale=0.001)

# backend = CUDABackend(); workgroup = 32
backend = CPU(); workgroup = 1024

mesh_dev = adapt(backend, mesh)

periodic1 = (Periodic(:top, :bottom),)
# periodic2 = (Periodic(:side1, :side2),)
periodic2 = Symmetry.([:side1, :side2])

velocity = [0.25, 0.0, 0.0]
nu = 1e-3
Re = velocity[1]*0.1/nu

model = Physics(
    flow = Incompressible(), material = Newtonian(nu=nu), # steady and unsteady tests
    # turbulence = Smagorinsky(),
    domain = mesh_dev
    )

BCs= (
        U = [
            Dirichlet(:inlet, velocity),
            Zerogradient(:outlet),
            Wall(:plate, [0.0, 0.0, 0.0]),
            periodic1...,
            periodic2...
        ],
        p = [
            Zerogradient(:inlet),
            Dirichlet(:outlet, 0.0),
            Wall(:plate),
            periodic1...,
            periodic2...
        ],
        nut = [
            Dirichlet(:inlet, 0.0),
            Extrapolated(:outlet),
            Dirichlet(:plate, 0.0),
            periodic1...,
            periodic2...
        ]
    )

divergence = Linear() # Upwind() Linear() LUST()
schemes = (
    U = Schemes(divergence=divergence, gradient=Gauss()),
    p = Schemes(gradient=Gauss())
)


solvers = (
    U = SolverSetup(
        relax       = 0.7,
        rtol = 1e-3
    ),
    p = SolverSetup(
        relax       = 0.3,
        rtol = 1e-3
    )
)

time = Steady(iterations=1000)

config = Configuration(
    solvers=solvers, schemes=schemes, boundaries=BCs, initial = (U = velocity, p = 0.0))

GC.gc(true)


sim = run!(Simulation(model, config; time = time, output = Output(every = Iterations(100), format = OpenFOAM()), workgroup = workgroup)) # 353 iterations!

using Plots
fig = plot(; xlims=(0,time.iterations), ylims=(1e-10, 1e-1))
plot!(fig, sim.log.Ux.step, sim.log.Ux.initial_residual, yscale=:log10, label="Ux")
plot!(fig, sim.log.Ux.step, sim.log.Uy.initial_residual, yscale=:log10, label="Uy")
plot!(fig, sim.log.Ux.step, sim.log.p.initial_residual, yscale=:log10, label="p")
fig
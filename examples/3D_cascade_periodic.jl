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
# periodic2 = construct_periodic(mesh, backend, :side1, :side2)
periodic2 = Symmetry.([:side1, :side2])

velocity = [0.25, 0.0, 0.0]
nu = 1e-3
Re = velocity[1]*0.1/nu

model = Physics(
    time = Steady(),
    # time = Transient(),
    flow = Incompressible(), material = Newtonian(nu=nu), # steady and unsteady tests
    # turbulence = LES{Smagorinsky}(),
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

divergence = Linear # Upwind Linear LUST
schemes = (
    # transient: U = Schemes(time=Euler, divergence=divergence, gradient=Gauss)

    # Steady schemes
    U = Schemes(divergence=divergence, gradient=Gauss()),
    p = Schemes(gradient=Gauss())
)


solvers = (
    U = SolverSetup(
        solver      = Bicgstab(), #Cg(), # Bicgstab(), Gmres(), #Cg()
        preconditioner = Jacobi(),
        convergence = 1e-7,
        # transient setup: atol = 1e-6, relax = 1

        # steady setup
        relax       = 0.7,
        rtol = 1e-3
    ),
    p = SolverSetup(
        solver      = Cg(), #Gmres(), #Cg(), # Bicgstab(), Gmres()
        preconditioner = Jacobi(),
        convergence = 1e-7,
        # transient setup: atol = 1e-6, relax = 1

        # steady setup
        relax       = 0.3,
        rtol = 1e-3
    )
)

runtime = Runtime(
    iterations=1000) # steady setup
    # iterations=1000, time_step=1e-3, write_interval=100) # transient setup

config = Configuration(
    solvers=solvers, schemes=schemes, boundaries=BCs, initial = (U = velocity, p = 0.0))

GC.gc(true)


sim = run!(Simulation(model, config; runtime = runtime, output = Output(every = Iterations(100), format = OpenFOAM()), workgroup = workgroup)) # 353 iterations!

using Plots
fig = plot(; xlims=(0,runtime.iterations), ylims=(1e-10, 1e-1))
plot!(fig, 1:runtime.iterations, sim.log.Ux.initial_residual, yscale=:log10, label="Ux")
plot!(fig, 1:runtime.iterations, sim.log.Uy.initial_residual, yscale=:log10, label="Uy")
plot!(fig, 1:runtime.iterations, sim.log.p.initial_residual, yscale=:log10, label="p")
fig
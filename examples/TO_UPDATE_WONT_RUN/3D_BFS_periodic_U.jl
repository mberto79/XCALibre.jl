using XCALibre
using CUDA
using Adapt

mesh_file = "unv_sample_meshes/BFS_UNV_3D_hex_5mm.unv"
mesh = UNV3D_mesh(mesh_file, scale=0.001)

# backend = CUDABackend(); workgroup = 32
backend = CPU(); workgroup = 1024

mesh_dev = adapt(backend, mesh)

velocity = [1.5, 0.0, 0.8]
nu = 1e-4
Re = velocity[1]*0.1/nu

model = Physics(
    time = Transient(),
    flow = Incompressible(), material = Newtonian(nu = nu),
    # turbulence = RANS{Laminar}(),
    turbulence = Smagorinsky(),
    domain = mesh_dev
    )

periodic = (Periodic(:side1, :side2),)
    
@assign! model momentum U (
    Dirichlet(:inlet, velocity),
    Neumann(:outlet, 0.0),
    # Dirichlet(:wall, [0.0, 0.0, 0.0]),
    Wall(:wall, [0.0, 0.0, 0.0]),
    Dirichlet(:top, [0.0, 0.0, 0.0]),
    # Neumann(:top, 0.0),
    periodic...
)

@assign! model momentum p (
    Neumann(:inlet, 0.0),
    Dirichlet(:outlet, 0.0),
    Neumann(:wall, 0.0),
    Neumann(:top, 0.0),
    periodic...
)

schemes = (
    U = Schemes(divergence=LUST(), gradient=Midpoint()),
    p = Schemes(gradient=Midpoint())
    # p = Schemes()
)


solvers = (
    U = SolverSetup(
        model.momentum.U;
        solver      = Bicgstab(), #Cg(), # Bicgstab(), Gmres(), #Cg()
        preconditioner = Jacobi(),
        convergence = 1e-7,
        # relax       = 0.8,
        relax       = 1.0,
        rtol = 0.0,
        atol = 1e-5
    ),
    p = SolverSetup(
        model.momentum.p;
        solver      = Cg(), #Gmres(), #Cg(), # Bicgstab(), Gmres()
        preconditioner = Jacobi(),
        convergence = 1e-7,
        # relax       = 0.2,
        relax       = 0.7,
        rtol = 0.0,
        atol = 1e-6
    )
)

runtime = Runtime(iterations=2000, dt=1e-3)

config = Configuration(
    solvers=solvers, schemes=schemes, boundaries=BCs, initial = (U = [0.0,0.0,0.0], p = 0.0), time = Euler())

GC.gc(true)


sim = run!(Simulation(model, config; runtime = runtime, output = Output(every = Iterations(50)), workgroup = workgroup, overwrite = true))

plot(; xlims=(0,1000))
plot!(1:length(Rx), Rx, yscale=:log10, label="Ux")
plot!(1:length(Ry), Ry, yscale=:log10, label="Uy")
plot!(1:length(Rp), Rp, yscale=:log10, label="p")

# # PROFILING CODE

using Profile, PProf

GC.gc()
initialise!(sim[:U], velocity)

Profile.Allocs.clear()
Profile.Allocs.@profile sample_rate=1 begin 
    sim = run!(Simulation(model, config; runtime = runtime, output = Output(every = Iterations(50)), workgroup = workgroup, overwrite = true))
end

PProf.Allocs.pprof()

test(::Nothing, a) = print("nothing")
test(b, a) = print(a*a)

test(nothing, 1)
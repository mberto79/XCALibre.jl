# Three cases (fixed dt; adaptive max_courant=0.25,0.5), iteration counts chosen so each ends near t=2.5 s.
# Checks the mean outlet velocity magnitude is the same across cases despite different dt.


using XCALibre

grids_dir = pkgdir(XCALibre, "examples/0_GRIDS")
grid = "backwardFacingStep_10mm.unv"
mesh_file = joinpath(grids_dir, grid)

mesh = UNV2D_mesh(mesh_file, scale=0.001)

# backend = CUDABackend(); workgroup = 32
backend = CPU(); workgroup = 1024

mesh_dev = adapt(backend, mesh)

velocity = [0.5, 0.0, 0.0]
nu = 1e-3
Re = velocity[1]*0.1/nu

model = Physics(
    time = Transient(),
    flow = Incompressible(), material = Newtonian(nu = nu),
    domain = mesh_dev
    )

function inlet_velocity(coords, time, index)
    ux = 0.5 + 0.1 * sin(2π*0.1*time)
    return SVector(ux, 0.0, 0.0)
end

BCs = (
        U = [
            DirichletFunction(:inlet, inlet_velocity),
            Zerogradient(:outlet),
            Wall(:wall, [0.0, 0.0, 0.0]),
            Wall(:top, [0.0, 0.0, 0.0])
        ],
        p = [
            Zerogradient(:inlet),
            Dirichlet(:outlet, 0.0),
            Wall(:wall),
            Wall(:top)
        ]
    )

schemes = (
    U = Schemes(),
    p = Schemes()
)


solvers = (
    U = SolverSetup(
        solver      = Bicgstab(), # Bicgstab(), Gmres()
        preconditioner = Jacobi(),
        convergence = 1e-7,
        relax       = 1.0,
    ),
    p = SolverSetup(
        solver      = Cg(), # Bicgstab(), Gmres()
        preconditioner = Jacobi(),
        convergence = 1e-7,
        relax       = 1.0,
    )
)

runtime = Runtime(
    iterations=500, dt=0.005)

config = Configuration(
    solvers=solvers, schemes=schemes, boundaries=BCs, initial = (U = velocity, p = 0.0), time = Euler())

GC.gc()


sim = run!(Simulation(model, config; runtime = runtime, output = Output(every = Iterations(10)), workgroup = workgroup, overwrite = true, progress = false)) # 9.39k allocs

outlet_result_1 = surface_average(sim, :U, :outlet)

# fixed dt: end time is known, so the inlet must match the prescribed function there
t_end = 500*0.005
inlet_1 = surface_average(sim, :U, :inlet)
@test inlet_1[1] ≈ inlet_velocity(nothing, t_end, 1)[1]



adaptive = Adaptive(
        initial=0.005,
        max_courant=0.25,
        min_shrink=0.1,
        max_grow=1.2
    )
    
runtime = Runtime(
    iterations=717, dt=adaptive)

config = Configuration(
    solvers=solvers, schemes=schemes, boundaries=BCs, initial = (U = velocity, p = 0.0), time = Euler())

GC.gc()


sim = run!(Simulation(model, config; runtime = runtime, output = Output(every = Iterations(10)), workgroup = workgroup, overwrite = true, progress = false)) # 9.39k allocs

outlet_result_2 = surface_average(sim, :U, :outlet)



adaptive = Adaptive(
        initial=0.005,
        max_courant=0.5,
        min_shrink=0.1,
        max_grow=1.2
    )
    
runtime = Runtime(
    iterations=359, dt=adaptive)

config = Configuration(
    solvers=solvers, schemes=schemes, boundaries=BCs, initial = (U = velocity, p = 0.0), time = Euler())

GC.gc()


sim = run!(Simulation(model, config; runtime = runtime, output = Output(every = Iterations(10)), workgroup = workgroup, overwrite = true, progress = false)) # 9.39k allocs

outlet_result_3 = surface_average(sim, :U, :outlet)



n1 = norm(outlet_result_1)
n2 = norm(outlet_result_2)
n3 = norm(outlet_result_3)

@test isapprox(n2, n1; rtol=0.01)
@test isapprox(n3, n1; rtol=0.01)

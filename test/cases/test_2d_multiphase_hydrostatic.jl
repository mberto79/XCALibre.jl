# In this case, a hydrostatic water-air column is initialised.
#       After 10,000 iterations velocity currents must not develop if discretisation is consistent.
#       *Note: test is currently reduced to 1,000 iterations to save time.


using XCALibre
using Test
using LinearAlgebra

scaling = 0.001 

grids_dir = pkgdir(XCALibre, "examples/0_GRIDS")
grid = "quad100.unv"
mesh_file = joinpath(grids_dir, grid)
mesh = UNV2D_mesh(mesh_file, scale=scaling)

backend = CPU(); workgroup = AutoTune()

mesh_dev = adapt(backend, mesh)

noSlipVelocity = [0.0, 0.0, 0.0]

gravity = [0.0, -9.81, 0.0]


model = Physics(
    flow = VOF(gravity=gravity),
    material = TwoPhaseMixture(tracked=:phase1, sigma=0.0, phase1=Newtonian(rho=1000.0, mu=1.0e-3), phase2=Newtonian(rho=1.2, mu=1.8e-5)),
    domain = mesh_dev
    )

operating_pressure = 0.0


BCs = (
        U = [
            Wall(:inlet, noSlipVelocity),
            Wall(:outlet, noSlipVelocity),
            Extrapolated(:top), 
            Wall(:bottom, noSlipVelocity),
        ],
        p_rgh = [
            Zerogradient(:inlet),
            Zerogradient(:outlet),
            Zerogradient(:bottom),
            # Zerogradient(:top),
            Dirichlet(:top, 0.0),
        ],
        alpha = [
            Zerogradient(:inlet),
            Zerogradient(:outlet),
            Zerogradient(:bottom),
            Extrapolated(:top),
        ]
    )

schemes = (
    U =     Schemes(divergence=Upwind(), laplacian=Corrected()),
    p =     Schemes(gradient=Gauss(),    laplacian=Corrected()),
    p_rgh = Schemes(gradient=Gauss(),    laplacian=Corrected()),
    alpha = Schemes(divergence=Upwind(), laplacian=Corrected()),
)

solvers = (
    U = SolverSetup(
        solver      = Bicgstab(),
        rtol        = 0.0,
        atol        = 1.0e-5
    ),
    p_rgh = SolverSetup(
        solver      = Cg(),
        rtol        = 0.0,
        atol        = 1.0e-7
        
    ),
    alpha = SolverSetup(
        solver      = Bicgstab(),
        rtol        = 0.0,
        atol        = 1.0e-5
    )
)


time = Transient(dt=1.0e-5, iterations=200)
config  = Configuration(algorithm=VOFPISO(cAlpha=0.0), solvers=solvers, schemes=schemes, boundaries=BCs,
    initial = (p_rgh = 0.0, U = noSlipVelocity, alpha = Box([0.0, 0.0, -0.5], [1.0, 0.5, 0.5]; inside=1.0)))

GC.gc()


sim = run!(Simulation(model, config; time = time, output = Output(every = Iterations(20000)), workgroup = workgroup, progress = false))

U = sim[:U]
vel_mag = sqrt.(U.x.values.^2 .+ U.y.values.^2 .+ U.z.values.^2)
mean_vel_mag = sum(vel_mag) / length(vel_mag)
@test mean_vel_mag < 1e-8

# Hydrostatic balance between the lowest and highest cell centres (interface at y = 0.5)
cell_y = [c.centre[2] for c ∈ mesh.cells]
lo, hi = argmin(cell_y), argmax(cell_y)
p = sim[:p].values
@test p[lo] - p[hi] ≈ 1000.0*9.81*(0.5 - cell_y[lo]) + 1.2*9.81*(cell_y[hi] - 0.5) rtol=1e-3

# In this case, a column of water is generated in a rectangular domain.
#       It is then displaced by gravity until it hits a wall and starts sloshing.
#       The test verifies mass conservation and water redistrubution on the bottom wall.

using XCALibre
using Test

scaling = 0.001

grids_dir = pkgdir(XCALibre, "examples/0_GRIDS")
grid = "quad40.unv"
mesh_file = joinpath(grids_dir, grid)
mesh = UNV2D_mesh(mesh_file, scale=scaling)

backend = CPU(); workgroup = AutoTune()
mesh_dev = adapt(backend, mesh)

noSlipVelocity = [0.0, 0.0, 0.0]

gravity = [0.0, -9.81, 0.0]

model = Physics(
    time = Transient(),
    flow = VOF(gravity=gravity),
    material = TwoPhaseMixture(sigma=0.072, phase1=Newtonian(rho=1000.0, mu=1.0e-3), phase2=Newtonian(rho=1.2, mu=1.8e-5)),
    domain = mesh_dev
    )

operating_pressure = 0.0

BCs = (
        U = [
            Wall(:inlet, noSlipVelocity),
            Wall(:outlet, noSlipVelocity),
            Zerogradient(:top),
            Wall(:bottom, noSlipVelocity),
        ],
        p_rgh = [
            Zerogradient(:inlet),
            Zerogradient(:outlet),
            Zerogradient(:bottom),
            Dirichlet(:top, 0.0),
        ],
        alpha = [
            Zerogradient(:inlet),
            Zerogradient(:outlet),
            Zerogradient(:bottom),
            Zerogradient(:top),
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
        preconditioner = Jacobi(),
        convergence = 1e-7,
        relax       = 1.0,
        rtol        = 0.0,
        atol        = 1.0e-5
    ),
    p_rgh = SolverSetup(
        solver      = Cg(),
        preconditioner = Jacobi(),
        convergence = 1e-7,
        relax       = 1.0,
        rtol        = 0.0,
        atol        = 1.0e-5
    ),
    alpha = SolverSetup(
        solver      = Bicgstab(),
        preconditioner = Jacobi(),
        convergence = 1e-7,
        relax       = 1.0,
        rtol        = 0.0,
        atol        = 1.0e-5
    )
)

runtime = Runtime(iterations=1000, dt=1.0e-4)
# Water column: bottom-left corner up to (0.3, 0.4) m
water = Box([0.0, 0.0, -0.5], [0.3, 0.4, 0.5]; inside=1.0)
config  = Configuration(algorithm=VOFPISO(cAlpha=1.0), solvers=solvers, schemes=schemes, boundaries=BCs,
    initial = (p = operating_pressure, U = noSlipVelocity, alpha = water), time = Euler())

GC.gc()

sim = Simulation(model, config; runtime = runtime, output = Output(every = Iterations(500)), workgroup = workgroup, progress = false)

# Total water volume before the solve
cell_volumes = [c.volume for c ∈ mesh.cells]
initial_water_volume = sum(sim[:alpha].values .* cell_volumes)
cell_y = [c.centre[2] for c ∈ mesh.cells]
com_y(alpha) = sum(alpha .* cell_volumes .* cell_y)/sum(alpha .* cell_volumes)
initial_com_y = com_y(sim[:alpha].values)
initial_bottom = surface_average(sim, :alpha, :bottom)

run!(sim)


# 1) Mass conservation: total water volume must be unchanged
final_water_volume = sum(sim[:alpha].values .* cell_volumes)
@test final_water_volume ≈ initial_water_volume rtol=1e-7

@test all(-1e-6 .<= sim[:alpha].values .<= 1 + 1e-6)
@test com_y(sim[:alpha].values) < initial_com_y # column collapses under gravity

# 2) The collapsed column should cover the floor: bottom boundary is ~all water
bottom_alpha = surface_average(sim, :alpha, :bottom)
@test bottom_alpha > initial_bottom + 0.05 # water front spreads along the floor

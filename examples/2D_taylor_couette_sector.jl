# Flow between two cylinders, the inner one turning, on one sixth of the annulus: the two cuts are one rotational periodic pair.
using XCALibre
using StaticArrays, LinearAlgebra

r1, r2 = 0.01, 0.02 # [m] radii of the cylinders
angle = π/3
omega = 1.0 # [rad/s]
nu = 1e-4 # [m2/s]

# a block in (r/r2, θ), its points then moved to (x, y)
points = [Point(r1/r2, 0.0, 0.0), Point(1.0, 0.0, 0.0), Point(r1/r2, angle, 0.0), Point(1.0, angle, 0.0)]
edges = [line!(points, 1, 2, 24), line!(points, 3, 4, 24), line!(points, 1, 3, 30), line!(points, 2, 4, 30)]
patches = [Patch(:inner, [3]), Patch(:outer, [4]), Patch(:cut1, [1]), Patch(:cut2, [2])]
block = generate!(MeshBuilder2D(points, edges, patches, [quad(edges, [1, 2, 3, 4])]))
mesh = XCALibre.UNV2.update_mesh_format(block, Int32, Float64)
mesh.node_coords .= [r2*x[1]*SVector(cos(x[2]), sin(x[2]), 0.0) for x ∈ mesh.node_coords]
compute_geometry!(mesh)

# backend = CUDABackend(); workgroup = 32
backend = CPU(); workgroup = AutoTune()

model = Physics(flow = Incompressible(), material = Newtonian(nu = nu), domain = adapt(backend, mesh))

cuts = Periodic(:cut1, :cut2; axis = (0, 0, 1))
boundaries = (
    U = [cuts, RotatingWall(:inner; omega, centre = (0, 0, 0), axis = (0, 0, 1)), Wall(:outer, (0, 0, 0))],
    p = [cuts, Wall(:inner), Wall(:outer)]
)

config = Configuration(;
    boundaries,
    initial = (U = (0, 0, 0), p = 0.0),
    schemes = (U = Schemes(divergence = LinearUpwind()), p = Schemes()),
    solvers = (U = SolverSetup(relax = 0.8, rtol = 1e-2), p = SolverSetup(relax = 0.3, rtol = 1e-3, solver = Cg())),
    algorithm = SIMPLE(pref = 0.0)
)

sim = run!(Simulation(model, config; time = Steady(iterations = 1000), output = nothing, workgroup))

# the exact velocity, along the circles: u = a r + b/r
a, b = -omega*r1^2/(r2^2 - r1^2), omega*r1^2*r2^2/(r2^2 - r1^2)
centres, U = adapt(CPU(), model.domain).cell_centre, adapt(CPU(), sim[:U])
deviation = maximum(norm(U[i] - SVector(-x[2], x[1], 0)*(a + b/dot(x, x))) for (i, x) ∈ enumerate(centres))
println("largest difference from the exact velocity: ", round(100*deviation/(omega*r1); digits = 2), "% of the speed of the wall")

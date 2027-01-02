using XCALibre

grids_dir = pkgdir(XCALibre, "examples/0_GRIDS")
grid = "taylor_couette_200_10.unv"
mesh_file = joinpath(grids_dir, grid)

mesh = UNV2D_mesh(mesh_file, scale=0.001)

backend = CPU(); workgroup = workgroupsize(mesh)

mesh_dev = adapt(backend, mesh)

rpm = 100
centre = [0,0,0]
axis = [0,0,1]
nu = 1e-3

model = Physics(
    time = Steady(),
    flow = Incompressible(), material = Newtonian(nu = nu),
    domain = mesh_dev
    )

BCs = (
        U = [
            RotatingWall(:inner_wall, rpm=rpm, centre=centre, axis=axis),
            Wall(:outer_wall, [0,0,0]),
        ],
        p = [
            Zerogradient(:inner_wall),
            Wall(:outer_wall),
        ]
    )


schemes = (
    U = Schemes(divergence = Upwind()),
    p = Schemes()
)


solvers = (
    U = SolverSetup(
        solver      = Bicgstab(), # Bicgstab(), Gmres()
        preconditioner = Jacobi(), # ILU0GPU, Jacobi, DILU
        convergence = 1e-7,
        relax       = 0.8,
        rtol = 1e-2
    ),
    p = SolverSetup(
        solver      = Cg(), # Bicgstab(), Gmres(), Cg()
        preconditioner = Jacobi(), # IC0GPU, Jacobi, DILU
        convergence = 1e-7,
        relax       = 0.2,
        rtol = 1e-3
    )
)

runtime = Runtime(
    iterations=100)

config = Configuration(
    solvers=solvers, schemes=schemes, boundaries=BCs, initial = (U = [0,0,0], p = 0.0))

GC.gc()


sim = run!(Simulation(model, config; runtime = runtime, output = nothing, workgroup = workgroup, progress = false))

bc = sim.region.numerics.boundaries.U[1] # bound: vectors static, omega a float
@test bc isa RotatingWall && bc.value.centre isa SVector && bc.value.axis isa SVector && bc.value.omega isa AbstractFloat

wall_avg = surface_average(sim, :U, :inner_wall)

# Test that the average of individual velocity components is zero
@test wall_avg[1] ≈ zero(eltype(wall_avg)) atol=1e-10
@test wall_avg[2] ≈ zero(eltype(wall_avg)) atol=1e-10
@test wall_avg[3] ≈ zero(eltype(wall_avg)) atol=1e-10


# Check that the mean of the magnitude is similar to the analytical expression
wall_mean_mag = 0.0
wall_faces_range = mesh.boundaries[boundary_index(mesh.boundaries, :inner_wall)].IDs_range
for fID ∈ wall_faces_range
    global wall_mean_mag += norm(sim[:Uf][fID])
end
wall_mean_mag /= length(wall_faces_range)

@test rpm*2π/60*0.1 ≈ wall_mean_mag atol = 1e-3



# Analytic u_θ = A r + B/r, with u_θ(R1) = W R1 and u_θ(R2) = 0
R1 = 0.1
outer = mesh.boundaries[boundary_index(mesh.boundaries, :outer_wall)].IDs_range
R2 = sum(norm(mesh.faces[fID].centre) for fID ∈ outer)/length(outer)
W = rpm*2π/60
A = -W*R1^2/(R2^2 - R1^2)
B = W*R1^2*R2^2/(R2^2 - R1^2)
U = sim[:U]
err2 = 0.0; ref2 = 0.0
for (cID, c) ∈ enumerate(mesh.cells)
    r = norm(c.centre[1:2])
    uθ = (c.centre[1]*U.y[cID] - c.centre[2]*U.x[cID])/r
    ua = A*r + B/r
    global err2 += (uθ - ua)^2
    global ref2 += ua^2
end
l2err = sqrt(err2/ref2)
@test l2err < 0.05

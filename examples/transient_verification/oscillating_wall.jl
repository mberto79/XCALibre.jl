using XCALibre
using StaticArrays

# Stokes' oscillating wall (piso!): the bottom wall of a periodic channel moves as u = sin(ωt)
# through a DirichletFunction, so boundary values must be taken at the scheme's time level.
# Error against CrankNicolson at Δt/16 (no closed form for the start-up on a finite channel).

ny = 20  # Mesh: 2 × 20 cells, periodic in x
points = [Point(0.0, 0.0, 0.0), Point(0.1, 0.0, 0.0), Point(0.0, 1.0, 0.0), Point(0.1, 1.0, 0.0)]
edges = [line!(points, 1, 2, 2), line!(points, 3, 4, 2),
    line!(points, 1, 3, ny), line!(points, 2, 4, ny)]
patches = [Patch(:left, [3]), Patch(:right, [4]), Patch(:bottom, [1]), Patch(:top, [2])]
blocks = [quad(edges, [1, 2, 3, 4])]
mesh = generate!(MeshBuilder2D(points, edges, patches, blocks))
mesh = XCALibre.UNV2.update_mesh_format(mesh, Int64, Float64)

backend = CPU(); workgroup = 1024

periodic_x = (Periodic(:left, :right),)

ω = 10pi # 5 periods per unit time
wall_velocity(coords, t, i) = SVector(sin(ω*t), 0.0, 0.0)
tend = 0.1

function run_case(timeScheme, dt)
    model = Physics(
        time = Transient(),
        flow = Incompressible(), material = Newtonian(nu = 0.1),
        domain = mesh
        )

    BCs = (
            U = [
                DirichletFunction(:bottom, wall_velocity),
                Dirichlet(:top, [0.0, 0.0, 0.0]),
                periodic_x...
            ],
            p = [
                Zerogradient(:bottom),
                Zerogradient(:top),
                periodic_x...
            ]
        )

    schemes = (
        U = Schemes(divergence=Linear(), gradient=Gauss()),
        p = Schemes(gradient=Gauss())
    )

    # tight tolerances: the solver error must stay below the temporal error
    solvers = (
        U = SolverSetup(
            solver = Bicgstab(),
            preconditioner = Jacobi(),
            convergence = 1e-12,
            relax = 1.0,
            rtol = 1e-12,
            atol = 1e-15
        ),
        p = SolverSetup(
            solver = Cg(),
            preconditioner = Jacobi(),
            convergence = 1e-12,
            relax = 1.0,
            rtol = 1e-12,
            atol = 1e-15
        )
    )

    runtime = Runtime(iterations=round(Int, tend/dt), dt=dt)

    config = Configuration(
        solvers=solvers, schemes=schemes, boundaries=BCs, initial = (U = [0.0, 0.0, 0.0], p = 0.0), time = timeScheme(), algorithm = PISO(pref = 0.0))


    sim = run!(Simulation(model, config; runtime = runtime, output = nothing, workgroup = workgroup, overwrite = true, progress = false))

    return copy(sim[:U].x.values)
end

# Scheme comparison: max error at t = tend against the reference, observed order
dts = [0.01, 0.005, 0.0025, 0.00125]
Ux_ref = run_case(CrankNicolson, dts[end]/16)
time_schemes = ["Euler" => Euler, "CrankNicolson" => CrankNicolson]
errors = Dict{String,Vector{Float64}}()
orders = Dict{String,Vector{Float64}}()
for (name, timeScheme) ∈ time_schemes
    errors[name] = [maximum(abs.(run_case(timeScheme, dt) .- Ux_ref)) for dt ∈ dts]
    orders[name] = log2.(errors[name][1:end-1] ./ errors[name][2:end])
end

println("\nStokes oscillating wall (piso!), error of Ux at t = $tend against a Δt/16 reference")
println(rpad("dt", 12), join((rpad(name, 30) for (name, _) ∈ time_schemes)))
for i ∈ eachindex(dts)
    row = map(time_schemes) do (name, _)
        o = i > 1 ? "  (order $(round(orders[name][i-1], digits=2)))" : ""
        rpad("$(round(errors[name][i], sigdigits=3))$o", 30)
    end
    println(rpad(dts[i], 12), join(row))
end

results = (; dts, errors, orders)

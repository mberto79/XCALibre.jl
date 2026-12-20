using XCALibre

# Decaying shear wave u = sin(2πy) with Smagorinsky (PISO): ν_t varies in space and time,
# so CrankNicolson must extrapolate it to tⁿ⁺¹. Error against CrankNicolson at Δt/16.
# (WALE gives ν_t = 0 in pure shear.)

ny = 20  # Mesh: 2 × 20 cells, periodic in x and y
points = [Point(0.0, 0.0, 0.0), Point(0.1, 0.0, 0.0), Point(0.0, 1.0, 0.0), Point(0.1, 1.0, 0.0)]
edges = [line!(points, 1, 2, 2), line!(points, 3, 4, 2),
    line!(points, 1, 3, ny), line!(points, 2, 4, ny)]
patches = [Patch(:left, [3]), Patch(:right, [4]), Patch(:bottom, [1]), Patch(:top, [2])]
blocks = [quad(edges, [1, 2, 3, 4])]
mesh = generate!(MeshBuilder2D(points, edges, patches, blocks))
mesh = XCALibre.UNV2.update_mesh_format(mesh, Int64, Float64)

backend = CPU(); workgroup = 1024

periodic_x = (Periodic(:left, :right),)
periodic_y = (Periodic(:bottom, :top),)

tend = 1.0

function run_case(timeScheme, dt)
    model = Physics(
        time = Transient(),
        flow = Incompressible(), material = Newtonian(nu = 1e-3),
        turbulence = Smagorinsky(C=1.0),
        domain = mesh
        )

    BCs = (
            U = [periodic_x..., periodic_y...],
            p = [periodic_x..., periodic_y...],
            nut = [periodic_x..., periodic_y...]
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
        solvers=solvers, schemes=schemes, boundaries=BCs, initial = (U = x -> [sin(2pi*x[2]), 0.0, 0.0], p = 0.0), time = timeScheme(), algorithm = PISO(pref = 0.0))

    # no initial nut: the driver derives ν_t of the initial field at start-up
    sim = run!(Simulation(model, config; runtime = runtime, output = nothing, workgroup = workgroup, overwrite = true, progress = false))

    return copy(sim[:U].x.values)
end

# Scheme comparison: max error at t = tend against the reference, observed order
dts = [0.05, 0.025, 0.0125]
Ux_ref = run_case(CrankNicolson, dts[end]/16)
time_schemes = ["Euler" => Euler, "CrankNicolson" => CrankNicolson]
errors = Dict{String,Vector{Float64}}()
orders = Dict{String,Vector{Float64}}()
for (name, timeScheme) ∈ time_schemes
    errors[name] = [maximum(abs.(run_case(timeScheme, dt) .- Ux_ref)) for dt ∈ dts]
    orders[name] = log2.(errors[name][1:end-1] ./ errors[name][2:end])
end

println("\nShear wave with Smagorinsky (PISO), error of Ux at t = $tend against a Δt/16 reference")
println(rpad("dt", 12), join((rpad(name, 30) for (name, _) ∈ time_schemes)))
for i ∈ eachindex(dts)
    row = map(time_schemes) do (name, _)
        o = i > 1 ? "  (order $(round(orders[name][i-1], digits=2)))" : ""
        rpad("$(round(errors[name][i], sigdigits=3))$o", 30)
    end
    println(rpad(dts[i], 12), join(row))
end

results = (; dts, errors, orders)

using XCALibre


grids_dir = pkgdir(XCALibre, "examples/0_GRIDS")
grid = "OF_pitzDaily/polyMesh"

mesh_file = joinpath(grids_dir, grid)
mesh = FOAM3D_mesh(mesh_file)
@test typeof(mesh) <: Mesh3
@test length(mesh.cells) == 12225
@test length(mesh.faces) == 49180
@test length(mesh.nodes) == 25012

backend = CPU(); workgroup = workgroupsize(mesh)

mesh_dev = adapt(backend, mesh) 



U_inlet = 10.0
velocity = [U_inlet, 0.0, 0.0]
k_inlet = 2e-05
nu = 1e-5
δt = 1e-05
wall_patches = [:upperWall, :lowerWall]

function run_les(turb; k_eq)
    model = Physics(
        time = Transient(),
        flow = Incompressible(), material = Newtonian(nu = nu),
        turbulence = turb,
        domain = mesh_dev
    )
    bcs = (
        U = [
            Dirichlet(:inlet, velocity),
            Zerogradient(:outlet),
            Empty(:frontAndBack),
            Wall.(wall_patches, Ref([0.0, 0.0, 0.0]))...
        ],
        p = [
            Zerogradient(:inlet),
            Dirichlet(:outlet, 0.0),
            Empty(:frontAndBack),
            Wall.(wall_patches, Ref(0.0))...
        ],
        nut = [
            Extrapolated(:inlet),
            Extrapolated(:outlet, 0.0),
            Empty(:frontAndBack),
            Dirichlet.(wall_patches, Ref(0.0))...
        ]
    )
    sch = (U = Schemes(divergence=Upwind(), gradient=Gauss()),
           p = Schemes(divergence=Upwind(), gradient=Gauss()))
    ss(solver) = SolverSetup(solver=solver, preconditioner=Jacobi(), convergence=1e-7, atol=1e-5, rtol=0.0, relax=1.0)
    sol = (U = ss(Bicgstab()), p = ss(Cg()))
    if k_eq
        bcs = merge(bcs, (k = [
            Dirichlet(:inlet, k_inlet),
            Zerogradient(:outlet),
            Empty(:frontAndBack),
            Dirichlet.(wall_patches, Ref(0.0))...
        ],))
        sch = merge(sch, (k = Schemes(divergence=Upwind(), gradient=Gauss()),))
        sol = merge(sol, (k = ss(Bicgstab()),))
    end
    BCs = bcs
    runtime = Runtime(iterations=30, dt=δt)
    config = Configuration(
        solvers=sol, schemes=sch, boundaries=BCs, initial = (U = [0.0, 0.0, 0.0], p = 0.0, nut = 0.0, (k_eq ? (k = k_inlet,) : (;))...), time = Euler(), algorithm = PISO(ncorrectors = 0, inner_loops = 2))

    sim = run!(Simulation(model, config; runtime = runtime, output = Output(every = Iterations(30), format = OpenFOAM()), workgroup = workgroup, progress = false, overwrite = true))

    inlet = surface_average(sim, :U, :inlet)
    outlet = surface_average(sim, :U, :outlet)
    @test inlet[1] ≈ 10
    @test outlet[1] ≈ 7.60 atol=0.1
    @test all(>=(0), sim[:nut].values)
    k_eq && @test all(>=(0), sim[:k].values)
end

@testset "KEquation" begin
    run_les(KEquation(); k_eq=true)
end
@testset "Smagorinsky" begin
    run_les(Smagorinsky(); k_eq=false)
end

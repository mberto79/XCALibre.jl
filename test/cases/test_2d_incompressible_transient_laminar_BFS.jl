using XCALibre

grids_dir = pkgdir(XCALibre, "examples/0_GRIDS")
grid = "backwardFacingStep_10mm.unv"

mesh_file = joinpath(grids_dir, grid)
mesh = UNV2D_mesh(mesh_file, scale=0.001)
@test typeof(mesh) <: Mesh2

workgroup = length(mesh.cells) ÷ Threads.nthreads() # workgroupsize(mesh)
backend = CPU()
mesh_dev = adapt(backend, mesh)

Umag = 0.5
velocity = [Umag, 0.0, 0.0]
nu = 1e-3
Re = velocity[1]*0.1/nu

function run_bfs(tscheme)
    model = Physics(
        time = Transient(),
        flow = Incompressible(), material = Newtonian(nu=nu),
        domain = mesh_dev
    )
    BCs = (
            U = [
                Dirichlet(:inlet, velocity),
                Extrapolated(:outlet),
                Wall(:wall, [0.0, 0.0, 0.0]),
                Dirichlet(:top, [0.0, 0.0, 0.0])
            ],
            p = [
                Extrapolated(:inlet),
                Dirichlet(:outlet, 0.0),
                Extrapolated(:wall),
                Extrapolated(:top)
            ]
        )
    schemes = (U = Schemes(), p = Schemes())
    solvers = (
        U = SolverSetup(solver=Bicgstab(), preconditioner=Jacobi(), convergence=1e-7, relax=1.0, rtol=1e-3),
        p = SolverSetup(solver=Gmres(), preconditioner=Jacobi(), convergence=1e-7, relax=1.0, rtol=1e-3)
    )
    # impulsive start from a non-solenoidal field: the start-up transient is not converged in Δt
    # (Euler and CrankNicolson differ by ~40% at 150 steps); at 1000 steps they agree to 0.5%
    runtime = Runtime(iterations=1000, dt=0.005)
    config = Configuration(
        solvers=solvers, schemes=schemes, boundaries=BCs, initial = (U = velocity, p = 0.0), time = tscheme())

    GC.gc()


    sim = run!(Simulation(model, config; runtime = runtime, output = Output(every = Iterations(1000)), workgroup = workgroup, overwrite = true, progress = false))

    inlet = surface_average(sim, :U, :inlet)
    outlet = surface_average(sim, :U, :outlet)
    @test outlet ≈ 0.5*inlet atol=0.1*Umag
    return sim
end

@testset "Euler" begin
    global simE = run_bfs(Euler)
end
@testset "CrankNicolson" begin
    simCN = run_bfs(CrankNicolson)
    @test mean(simCN[:U].x.values) ≈ mean(simE[:U].x.values) rtol=1e-2
end

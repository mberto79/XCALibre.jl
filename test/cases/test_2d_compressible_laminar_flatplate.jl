using XCALibre

grids_dir = pkgdir(XCALibre, "examples/0_GRIDS")
mesh = UNV2D_mesh(joinpath(grids_dir, "flatplate_2D_laminar.unv"), scale=0.001)
@test typeof(mesh) <: Mesh2

workgroup = workgroupsize(mesh)
backend = CPU()
mesh_dev = adapt(backend, mesh)

Umag = 0.2
velocity = [Umag, 0.0, 0.0]
nu = 1e-4
cp = 1005.0
gamma = 1.4
Pr = 0.7
Tin = 300.0
Twall = 310.0

function run_variant(viscosity; iterations=50)
    model = Physics(
        time = Steady(),
        flow = WeaklyCompressible(), material = IdealGas(; viscosity..., cp=cp, gamma=gamma, kappa = PrandtlNumber(Pr)),
        energy = SensibleEnthalpy(Tref=288.15),
        domain = mesh_dev
    )
    BCs = (
            U = [
                Dirichlet(:inlet, velocity),
                Extrapolated(:outlet),
                Wall(:wall, [0.0, 0.0, 0.0]),
                Symmetry(:top)
            ],
            p = [
                Extrapolated(:inlet),
                Dirichlet(:outlet, 100000.0),
                Wall(:wall),
                Symmetry(:top)
            ],
            he = [
                FixedTemperature(:inlet, Tin),
                Extrapolated(:outlet),
                FixedTemperature(:wall, Twall),
                Symmetry(:top)
            ],
        )
    schemes = (
        U = Schemes(divergence=Linear()),
        p = Schemes(divergence=Linear()),
        he = Schemes(divergence=Linear())
    )
    solvers = (
        U = SolverSetup(solver=Bicgstab(), preconditioner=Jacobi(), convergence=1e-7, relax=0.7, rtol=1e-1),
        p = SolverSetup(solver=Cg(), preconditioner=Jacobi(), convergence=1e-7, relax=0.3, rtol=1e-2),
        he = SolverSetup(solver=Bicgstab(), preconditioner=Jacobi(), convergence=1e-7, relax=0.7, rtol=1e-1)
    )
    runtime = Runtime(iterations=iterations)
    config = Configuration(
        solvers=solvers, schemes=schemes, boundaries=BCs, initial = (U = velocity, p = 100000.0, T = Tin))

    GC.gc()


    sim = run!(Simulation(model, config; runtime = runtime, output = Output(every = Iterations(iterations)), workgroup = workgroup, progress = false, overwrite = true))

    inlet = surface_average(sim, :U, :inlet)
    outlet = surface_average(sim, :U, :outlet)
    top = surface_average(sim, :U, :top)

    @test Umag ≈ inlet[1]
    @test Umag ≈ outlet[1] atol = 0.07
    @test Umag ≈ top[1] atol = 0.02

    T = sim[:T].values
    @test all(isfinite, T)
    @test minimum(T) > Tin - 1.0
    @test maximum(T) <= Twall + 1.0
    @test maximum(T) > Tin + 0.1
    @test all(>(0), sim[:rho].values)
end

@testset "constant viscosity" begin
    run_variant((nu=nu,))
end
@testset "Sutherland viscosity" begin
    run_variant((mu=Sutherland(mu_ref=1.8e-5, T_ref=288.15, S=110.4),))
end

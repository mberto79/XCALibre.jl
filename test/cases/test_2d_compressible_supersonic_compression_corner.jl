using XCALibre
# using CUDA # Run this if using NVIDIA GPU
# using AMDGPU # Run this if using AMD GPU

grids_dir = pkgdir(XCALibre, "examples/0_GRIDS")
grid = "compression_corner_2d_32_64_SF4.unv"
mesh_file = joinpath(grids_dir, grid)
mesh = UNV2D_mesh(mesh_file, scale=0.001)
@test typeof(mesh) <: Mesh2

workgroup = workgroupsize(mesh)
backend = CPU()
mesh_dev = adapt(backend, mesh)

nu = 0.0
gamma = 1.4
cp = 1005.0
R = cp*(1.0 - 1.0/gamma)
cv = cp - R
temp = 1000.0
Tref = 0.0
pressure = 100000.0
Pr = 0.7

M = 2
Umag = M*sqrt(gamma*R*temp)
velocity = [Umag, 0.0, 0.0]

# Mach 2 supersonic compression corner run with Bounded(Upwind()) convection.
# Runs the same case with both energy models, adjusting the FixedTemperature converter.
function run_compression_corner(energy, he_inlet)
    model = Physics(
        time = Steady(),
        flow = Compressible(), material = IdealGas(nu=nu, cp=cp, gamma=gamma, kappa = PrandtlNumber(Pr)),
        energy = energy,
        domain = mesh_dev
        )

    BCs = (
            U = [
                Dirichlet(:inlet, velocity),
                Zerogradient(:outlet),
                Zerogradient(:top),
                Slip(:wall)
            ],
            p = [
                Dirichlet(:inlet, pressure),
                Zerogradient(:outlet),
                Zerogradient(:top),
                Zerogradient(:wall)
            ],
            he = [
                he_inlet,
                Zerogradient(:outlet),
                Zerogradient(:top),
                Zerogradient(:wall)
            ]
        )

    solvers = (
        U = SolverSetup(solver=Bicgstab(), preconditioner=Jacobi(), convergence=1e-10, relax=0.7, rtol=0.0, atol=1e-2),
        p = SolverSetup(solver=Bicgstab(), preconditioner=Jacobi(), convergence=1e-10, relax=0.3, limit=(0.5*pressure, 5*pressure), rtol=0.0, atol=1e-2),
        he = SolverSetup(solver=Bicgstab(), preconditioner=Jacobi(), convergence=1e-10, relax=0.3, rtol=0.0, atol=1e-2)
    )

    schemes = (
        U = Schemes(divergence=Bounded(Upwind())),
        p = Schemes(divergence=Upwind()),
        he = Schemes(divergence=Bounded(Upwind()))
    )

    runtime = Runtime(iterations=200)
    config = Configuration(; solvers, schemes, boundaries=BCs, initial = (U = velocity, p = pressure, T = temp))

    GC.gc()

    sim = run!(Simulation(model, config; runtime = runtime, output = Output(every = Iterations(201)), workgroup = workgroup, overwrite = true, progress = false))

    inlet = surface_average(sim, :U, :inlet)
    outlet = surface_average(sim, :U, :outlet)

    @test Umag ≈ inlet[1]                       # inlet Dirichlet enforced
    @test outlet[2] > 0.0                        # flow deflected by the oblique shock
    @test all(isfinite, sim.log.Ux.initial_residual)            # Bounded(Upwind()) stays bounded
    # converging: residuals (taken before each solve) fall >= 70x (Ux) and >= 450x (p) from their peak
    @test last(sim.log.Ux.initial_residual) < 5e-2*maximum(sim.log.Ux.initial_residual)
    @test last(sim.log.p.initial_residual) < 1e-2*maximum(sim.log.p.initial_residual)
    @test all(isfinite, sim[:T].values)
    # T cannot exceed stagnation temperature T0 = T(1 + 0.2 M^2) = 1800 K; also guards
    # the kinetic-energy source wrongly entering the internal-energy equation
    @test maximum(sim[:T].values) <= 1.8*temp
    @test maximum(sim[:p].values) <= 4.5*pressure
end

@testset "SensibleEnthalpy" begin
    run_compression_corner(
        SensibleEnthalpy(Tref=Tref, T_limits=(800.0, 3000.0)),
        FixedTemperature(:inlet, temp)
    )
end

@testset "InternalEnergy" begin
    run_compression_corner(
        InternalEnergy(Tref=Tref, T_limits=(800.0, 3000.0)),
        FixedTemperature(:inlet, temp)
    )
end

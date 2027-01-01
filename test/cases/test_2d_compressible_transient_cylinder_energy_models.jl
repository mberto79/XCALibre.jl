using XCALibre
# For GPU: using CUDA (NVIDIA) or using AMDGPU (AMD)

# CPISO cylinder at M=0.5: sensible-enthalpy and internal-energy runs must be physical and agree in the mean.
# The Crank-Nicolson case relies on the Time term being diagonal-only in the pressure-correction mass flux.

grids_dir = pkgdir(XCALibre, "examples/0_GRIDS")
grid = "cylinder_d10mm_25mm.unv"
mesh_file = joinpath(grids_dir, grid)
mesh = UNV2D_mesh(mesh_file, scale=0.001)
@test typeof(mesh) <: Mesh2

workgroup = workgroupsize(mesh)
backend = CPU()
mesh_dev = adapt(backend, mesh)

gamma = 1.4
cp = 1005.0
Pr = 0.7
nu = 1e-5
R = cp*(1.0 - 1.0/gamma)
cv = cp - R
T_inf = 300.0
p_inf = 101325.0
Tref = 0.0
Mach = 0.5
U_inf = Mach*sqrt(gamma*R*T_inf)
velocity = [U_inf, 0.0, 0.0]
noflow = [0.0, 0.0, 0.0]

function run_transient_cylinder(energy, he_inlet; tscheme=Euler)
    model = Physics(
        time = Transient(),
        flow = Compressible(), material = IdealGas(nu=nu, cp=cp, gamma=gamma, kappa = PrandtlNumber(Pr)),
        energy = energy,
        domain = mesh_dev
        )

    BCs = (
            U = [
                Dirichlet(:inlet, velocity),
                Zerogradient(:outlet),
                Dirichlet(:cylinder, noflow),
                Slip(:top),
                Slip(:bottom)
            ],
            p = [
                Dirichlet(:inlet, p_inf),
                Zerogradient(:outlet),
                Zerogradient(:cylinder),
                Zerogradient(:top),
                Zerogradient(:bottom)
            ],
            he = [
                he_inlet,
                Zerogradient(:outlet),
                Zerogradient(:cylinder),
                Zerogradient(:top),
                Zerogradient(:bottom)
            ]
        )

    solvers = (
        U = SolverSetup(solver=Bicgstab(), preconditioner=Jacobi(), convergence=1e-7, relax=0.8, rtol=1e-2),
        p = SolverSetup(solver=Bicgstab(), preconditioner=Jacobi(), convergence=1e-7, relax=0.3, limit=(0.1*p_inf, 10*p_inf), rtol=1e-2),
        he = SolverSetup(solver=Bicgstab(), preconditioner=Jacobi(), convergence=1e-7, relax=0.5, rtol=1e-2)
    )

    schemes = (
        U = Schemes(divergence=Upwind(), gradient=Gauss()),
        p = Schemes(gradient=Gauss()),
        he = Schemes(divergence=Upwind(), gradient=Gauss())
    )

    runtime = Runtime(iterations=30, dt=1e-6)
    config = Configuration(; solvers, schemes, boundaries=BCs, initial = (U = velocity, p = p_inf, T = T_inf), time = tscheme())

    GC.gc()

    run!(Simulation(model, config; runtime = runtime, output = Output(every = Iterations(31)), workgroup = workgroup, progress = false, overwrite = true))
end

simSE = run_transient_cylinder(
    SensibleEnthalpy(Tref=Tref, T_limits=(100.0, 3000.0)),
    FixedTemperature(:inlet, T_inf)
)
simIE = run_transient_cylinder(
    InternalEnergy(Tref=Tref, T_limits=(100.0, 3000.0)),
    FixedTemperature(:inlet, T_inf)
)

@testset "physical" begin
    for sim in (simSE, simIE)
        T = sim[:T].values
        @test all(isfinite, sim.log.Ux.initial_residual)
        @test all(isfinite, sim[:p].values)
        @test all(isfinite, T)
        # Mean temperature stays near the freestream; extremes remain physical (not clamped)
        @test 295.0 < mean(T) < 305.0
        @test minimum(T) > 120.0
        @test maximum(T) < 800.0
        @test mean(sim[:p].values) > 0.0
    end
end

@testset "energy models comparable" begin
    # Same physics, different energy variable: bulk fields must agree closely
    @test mean(simSE[:T].values) ≈ mean(simIE[:T].values) atol = 2.0
    @test mean(simSE[:p].values) ≈ mean(simIE[:p].values) rtol = 0.01
    @test mean(simSE[:U].x.values) ≈ mean(simIE[:U].x.values) rtol = 0.01
end

@testset "crank-nicolson time scheme" begin
    # Guards the mass-flux correction under Crank-Nicolson (its Time term is diagonal-only,
    # like Euler, so correct_mass_flux! must remain correct with it).
    simCN = run_transient_cylinder(
        SensibleEnthalpy(Tref=Tref, T_limits=(100.0, 3000.0)),
        FixedTemperature(:inlet, T_inf),
        tscheme = CrankNicolson
    )
    @test all(isfinite, simCN.log.Ux.initial_residual)
    @test all(isfinite, simCN[:p].values)
    @test 295.0 < mean(simCN[:T].values) < 305.0
    @test mean(simCN[:p].values) > 0.0
end

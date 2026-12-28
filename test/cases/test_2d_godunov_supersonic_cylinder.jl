using XCALibre

# ── mesh (shared across all sub-tests) ─────────────────────────────────────
grids_dir = pkgdir(XCALibre, "examples/0_GRIDS")
mesh_file = joinpath(grids_dir, "cylinder_d10mm_5mm.unv")
mesh = UNV2D_mesh(mesh_file, scale=0.001)
@test typeof(mesh) <: Mesh2

backend   = CPU()
workgroup = workgroupsize(mesh)
mesh_dev  = adapt(backend, mesh)

# ── freestream conditions at M=1.2 ─────────────────────────────────────────
gamma = 1.4
cp    = 1005.0
Pr    = 0.7
nu    = 1e-5
T_inf = 300.0
p_inf = 101325.0
R_gas = cp * (1.0 - 1.0/gamma)
a_inf = sqrt(gamma * R_gas * T_inf)
Mach  = 1.2
U_inf = Mach * a_inf

velocity = [U_inf, 0.0, 0.0]
noflow   = [0.0,   0.0, 0.0]

# ── helper to build a fresh model & BCs ────────────────────────────────────
# an LES model needs a transient run: steady ones are laminar
function make_model(mesh_dev; les=true)
    Physics(;
        flow = Compressible(), material = IdealGas(nu=nu, cp=cp, gamma=gamma, kappa = PrandtlNumber(Pr)),
        energy    = TotalEnergy(),
        domain    = mesh_dev,
        (les ? (; turbulence=Smagorinsky()) : (;))...
    )
end

function make_bcs(mesh_dev; slip=Slip)
    (
            U = [
                Dirichlet(:inlet,    velocity),
                Zerogradient(:outlet),
                Dirichlet(:cylinder, noflow),
                slip(:top),
                slip(:bottom)
            ],
            p = [
                Dirichlet(:inlet, p_inf),
                Zerogradient(:outlet),
                Zerogradient(:cylinder),
                Zerogradient(:top),
                Zerogradient(:bottom)
            ],
            T = [
                Dirichlet(:inlet, T_inf),
                Zerogradient(:outlet),
                Zerogradient(:cylinder),
                Zerogradient(:top),
                Zerogradient(:bottom)
            ],
            nut = [
                Extrapolated(:inlet),
                Extrapolated(:outlet),
                Zerogradient(:cylinder),
                Symmetry(:top),
                Symmetry(:bottom)
            ]
        )
end

solvers = (;) # explicit
initial = (U = velocity, p = p_inf, T = T_inf)
fields_schemes(gradient) = (U = Schemes(; gradient), p = Schemes(; gradient), T = Schemes(; gradient))

# a monitor series in postProcessing: one NamedTuple of its columns per row
function series(name)
    lines = readlines(joinpath("postProcessing", "$name.csv"))
    head = Tuple(Symbol(first(split(h, " ["))) for h ∈ split(lines[1], ',')) # names without their units
    [NamedTuple{head}(parse.(Float64, split(l, ','))) for l ∈ lines[2:end]]
end

steady_bcs(bcs) = (; bcs.U, bcs.p, bcs.T)

# ── sub-test runner ─────────────────────────────────────────────────────────
function run_godunov_test(flux, reconstruction, time; gradient=Gauss(), kw...)
    # `nothing` leaves `reconstruction` out, which selects the default (Upwind)
    algorithm = isnothing(reconstruction) ? Godunov(; flux, kw...) : Godunov(; flux, reconstruction, kw...)
    les, bcs = time isa Transient, make_bcs(mesh_dev)
    config = Configuration(; algorithm, solvers, schemes=fields_schemes(gradient), boundaries=les ? bcs : steady_bcs(bcs), initial)

    GC.gc(true)

    sim = run!(Simulation(make_model(mesh_dev; les), config; time, output = nothing,
        workgroup = workgroup, overwrite = true, progress = false))

    @test all(isfinite, sim.log.rho.initial_residual)

    rho_inf = p_inf/(R_gas*T_inf)
    rho, p, T = sim[:rho].values, sim[:p].values, sim[:T].values
    @test all(>(0), rho) && all(>(0), p) && all(>(0), T)
    @test maximum(p) < 6*p_inf # impulsive-start overshoot (observed ~4.2)
    @test maximum(rho) < 2.8*rho_inf
end

# ── Unique scheme combinations ─────────────────────────────────────────────
@testset "Scheme combinations" begin
    cases = [
        ("Rusanov+Upwind",          Rusanov(), Upwind(),          FEuler(), 1e-7,    Gauss()),
        ("HLLC+Upwind",             HLLC(),    Upwind(),          FEuler(), 1e-7,    Gauss()),
        ("HLLC+default recon",      HLLC(),    nothing,           FEuler(), 1e-7,    Gauss()),
        ("HLLC+MUSCL{VanLeer}",     HLLC(),    MUSCL(VanLeer()),  FEuler(), 1e-7,    Gauss()),
        ("HLLC+MUSCL{MinMod}",      HLLC(),    MUSCL(MinMod()),   FEuler(), 1e-7,    Gauss()),
        ("HLLC+MUSCL{Superbee}",    HLLC(),    MUSCL(Superbee()), FEuler(), 1e-7,    Gauss()),
        ("HLLC+MUSCL+LeastSquares", HLLC(),    MUSCL(VanLeer()),  FEuler(), 1e-7,    LeastSquares()),
        ("HLLC+MUSCL+RK2",          HLLC(),    MUSCL(VanLeer()),  RK2(),    1e-7,    Gauss()),
        ("HLLC+MUSCL+adaptive",     HLLC(),    MUSCL(VanLeer()),  FEuler(), Adaptive(initial=1e-7, max_courant=0.3), Gauss()),
    ]
    for (label, flux, recon, ts, time_step, gradient) in cases
        @testset "$label" begin
            # the start sends out a density peak of 3.1 rho_inf within 5 µs, whatever the step; the adaptive run goes past it
            run = time_step isa Adaptive ? (; end_time=2e-5) : (; iterations=30)
            run_godunov_test(flux, recon, Transient(ts; dt=time_step, run...); gradient)
        end
    end
end

# ── Local (per-cell) time stepping and multistage Runge-Kutta ───────────────
# FEuler and RK2 with local time stepping run in the turbulence_dt and far-field sets below
const STEADY = Steady(iterations=30, stop_when=nothing)
@testset "Local time stepping and multistage RK" begin
    for (label, ts) in [("RK3", RK3()), ("RK5", RK5())]
        @testset "LTS + $label" begin
            run_godunov_test(
                HLLC(), Upwind(), STEADY;
                pseudo_time=LocalTimeStepping(ts; max_courant=0.5, start_courant=0.1, ramp=20)
            )
        end
    end

    @testset "turbulence_dt option" begin
        for rule in (:min, :mean, :max)
            lts = LocalTimeStepping(FEuler(); max_courant=0.5, turbulence_dt=rule)
            @test isbitstype(typeof(lts))   # needed to pass it to GPU kernels
            run_godunov_test(HLLC(), Upwind(), STEADY; pseudo_time=lts)
        end
        @test_throws ArgumentError LocalTimeStepping(turbulence_dt=:median)
    end

    @testset "residuals and force history" begin
        config = Configuration(; algorithm=Godunov(flux=HLLC(), reconstruction=Upwind(), pseudo_time=LocalTimeStepping(RK3(); max_courant=0.5)), solvers,
            schemes=fields_schemes(Gauss()), boundaries=steady_bcs(make_bcs(mesh_dev)), initial)
        sim = run!(Simulation(make_model(mesh_dev; les=false), config; time = Steady(iterations=40, stop_when=nothing),
            output = nothing, workgroup = workgroup, overwrite = true, progress = false,
            monitors = (Forces(:cylinder; every=Iterations(10)),)))
        for k in (:rho, :rhoU, :rhoE)
            r = sim.log.series[k].initial_residual
            @test length(r) == 40 && all(isfinite, r)
        end
        @test sim.log.rho.initial_residual[1] > 0
        F = series("forces_cylinder")
        @test length(F) == 4 && all(f -> all(isfinite, (f.Fpx, f.Fpy, f.Fpz)), F)
    end
end

# ── Characteristic far field (U, p, T all Dirichlet), subsonic free stream ──
@testset "Characteristic far field" begin
    vel = [0.6 * a_inf, 0.0, 0.0]
    BCs = (
        U = [Dirichlet(:inlet, vel), Dirichlet(:outlet, vel), Slip(:cylinder),
             Dirichlet(:top, vel), Dirichlet(:bottom, vel)],
        p = [Dirichlet(:inlet, p_inf), Dirichlet(:outlet, p_inf), Zerogradient(:cylinder),
             Dirichlet(:top, p_inf), Dirichlet(:bottom, p_inf)],
        T = [Dirichlet(:inlet, T_inf), Dirichlet(:outlet, T_inf), Zerogradient(:cylinder),
             Dirichlet(:top, T_inf), Dirichlet(:bottom, T_inf)])
    config = Configuration(; algorithm=Godunov(flux=HLLC(), reconstruction=Upwind(),
            pseudo_time=LocalTimeStepping(RK2(); max_courant=0.5, start_courant=0.1, ramp=50)), solvers,
        schemes=fields_schemes(Gauss()), boundaries=BCs, initial=(U = vel, p = p_inf, T = T_inf))
    time = Steady(iterations=150, stop_when=nothing)
    sim = run!(Simulation(make_model(mesh_dev; les=false), config; time = time, output = nothing, workgroup = workgroup, overwrite = true, progress = false))
    @test all(isfinite, sim.log.rho.initial_residual)
    # the residual is the change over a step: at the same Courant number (0.1 at the start, 0.5 after the ramp) it falls
    @test sim.log.rho.initial_residual[end]/0.5 < sim.log.rho.initial_residual[1]/0.1
    p = sim[:p].values
    @test 0.2 * p_inf < minimum(p) && maximum(p) < 2.5 * p_inf
end

# ── Force history on Slip / Symmetry patches ────────────────────────────────
@testset "Viscous force on Slip and Symmetry patches" begin
    for (label, SlipBC) in [("Slip", Slip), ("Symmetry", Symmetry)]
        @testset "$label" begin
            config = Configuration(; algorithm=Godunov(flux=HLLC(), reconstruction=Upwind()), solvers,
                schemes=fields_schemes(Gauss()), boundaries=make_bcs(mesh_dev; slip=SlipBC), initial)
            sim = run!(Simulation(make_model(mesh_dev), config; time = Transient(FEuler(); dt=1e-7, iterations=10), output = nothing,
                workgroup = workgroup, overwrite = true, progress = false,
                monitors = (Forces(:cylinder; every=Iterations(5)), Forces(:top; every=Iterations(5)))))
            top, cylinder = series("forces_top"), series("forces_cylinder")
            @test length(top) == 2
            @test all(f -> (f.Fvx, f.Fvy, f.Fvz) == (0, 0, 0), top) # no shear on a slip patch
            @test all(f -> all(isfinite, (f.Fpx, f.Fpy, f.Fpz)) && f.Fpy != 0, top) # pressure force kept
            @test all(f -> all(isfinite, (f.Fvx, f.Fvy, f.Fvz)), cylinder)
            @test forces(sim, :top).viscous == zeros(3)
            @test forces(sim, :top).pressure ≈ [top[end].Fpx, top[end].Fpy, top[end].Fpz]
        end
    end
end

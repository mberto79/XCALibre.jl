# Time: dt-mode contract of TimeStepControl on every backend; Crank-Nicolson and BDF2 order 2 (conduction, PISO k-omega,
# variable steps, moving wall, cpiso! acoustics, advected Taylor-Green vortex; skewed impulsive cavity bounded), godunov!
# local time stepping, off the CPU equal to serial; Clock, Runtime forms, steady checks and set-up errors on the CPU.
include(joinpath(@__DIR__, "common.jl"))
include(joinpath(@__DIR__, "cases.jl"))
import XCALibre.Driver: TimeStepControl, ConvectiveCo, CourantCriterion, TimeStepLimit, courant_rate!, max_time_step,
    target_courant, update_time_step!, time_step, cell_time_step, courant_numbers, update_dt!, set_time_step!,
    check_steady_runtime, terms_dt
import XCALibre.Solvers: FilmCo, InterfaceCo
import XCALibre.Solve: AbstractTimeStepping, initial_time_step

cn_tight(solver) = SolverSetup(solver=solver, preconditioner=Jacobi(), convergence=1e-12, relax=1.0, rtol=1e-12, atol=1e-15)
cn_order(e) = log2(e[1]/e[2])
# observed order from three levels Δt, Δt/2, Δt/4 (Richardson): no reference solution needed
self_order(u1, u2, u4) = cn_order([maxdiff(u1, u2), maxdiff(u2, u4)])

# criterion with a uniform rate and its own Courant target, a fixed dt bound, prescribed steps: the extension points
struct UniformRate <: CourantCriterion
    rate::Float64
end
courant_rate!(rate, c::UniformRate, model, config) = (rate .= c.rate; nothing)
target_courant(::UniformRate, adaptive) = adaptive.maxAlphaCo

struct FixedBound <: TimeStepLimit
    dt::Float64
end
max_time_step(l::FixedBound, model, config) = l.dt

# steps dt/2, dt, 3dt/2, dt/2, ... (mean dt)
struct Steps{F} <: AbstractTimeStepping
    dt::F
end
initial_time_step(s::Steps) = s.dt/2
update_dt!(ctrl, s::Steps, model, config, iteration) = set_time_step!(ctrl, s.dt/2*mod1(iteration, 3))

# NEW SECTION: dt-mode contract on every backend
# unit square, Δx = 0.1: |U| = 2 gives a convective rate of 20 in every cell
const TS_MESH = backend_mesh(TB, test_mesh_2d(10, 10))

function ts_case(mode, U; time=Transient())
    model = declare(Physics(time=time, flow=Incompressible(), material=Newtonian(nu=1e-3), domain=TS_MESH))
    U isa Function ? initialise!(TS_MESH, model.flow.U, U) : initialise!(model.flow.U, U isa Number ? [U, 0.0, 0.0] : U)
    # the numerics a region holds
    config = Configuration(solvers=(;), schemes=(;), boundaries=(;), hardware=backend_hardware(TB),
        runtime=Runtime(; iterations=1, dt=mode))
    model, config
end

adaptive(; kw...) = Adaptive(; initial=0.01, max_courant=1.0, kw...)
lts(rule=:min) = LocalTimeStepping(maxCo=0.5, startCo=0.1, ramp=4, turbulence_dt=rule)
const CO = (ConvectiveCo(),)

# mode, criteria, keywords, |U|, iteration, then the expected dt and Courant numbers (at the dt before the update)
const TS_ROWS = [
    ("fixed", 0.01, CO, (;), 2.0, 2, 0.01, (0.2,)),
    ("adaptive: growth clamped", adaptive(min_shrink=0.5), CO, (;), 2.0, 2, 0.012, (0.2,)),
    ("adaptive: shrink clamped", adaptive(min_shrink=0.5), CO, (;), 200.0, 2, 0.005, (20.0,)),
    ("adaptive, explicit: never above the stability limit", adaptive(min_shrink=0.5), CO, (explicit=true,), 200.0, 2,
        1/2000, (20.0,)),
    ("adaptive: most restrictive criterion, each at its target", adaptive(max_alpha_courant=0.1, max_grow=10.0),
        (ConvectiveCo(), UniformRate(5.0)), (;), 2.0, 2, 0.02, (0.2, 0.05)),
    ("fixed with a limit", 0.01, CO, (limits=(FixedBound(0.004),),), 2.0, 2, 0.004, (0.08,)),
    ("adaptive with a limit", adaptive(max_grow=10.0), CO, (limits=(FixedBound(0.03),),), 2.0, 2, 0.03, (0.2,)),
    ("user mode", Steps(0.01), CO, (;), 2.0, 3, 0.015, (0.1,)),
    ("local, Courant ramp", lts(), CO, (explicit=true,), 2.0, 3, 0.3/20, (20.0,)), # Co = 0.1 + 0.4·2/4
]

@testset "time-step modes: $name" for (name, mode, criteria, kw, U, it, dt, co) ∈ TS_ROWS
    model, config = ts_case(mode, U)
    ctrl = TimeStepControl(criteria, model, config; kw...)
    @test update_time_step!(ctrl, model, config, it) === ctrl
    @test all(courant_numbers(ctrl) .≈ co)
    @test time_step(ctrl) ≈ dt
    c = cell_time_step(ctrl)
    @test all(≈(dt), c isa Number ? (c,) : gather_cells(TB, TS_MESH, c))
    @test terms_dt(ctrl, model.domain) ≈ dt # the step the Time terms read
    if TB.name === :cpu
        @test (@inferred update_time_step!(ctrl, model, config, it)) === ctrl
        @test (@allocated update_time_step!(ctrl, model, config, it)) < 2_048
    end
end

# a standalone transient equation takes the time step of its runtime, which stays on the host on every backend
function standalone_heat(tb; runtime=Runtime(iterations=1, dt=0.01))
    m = backend_mesh(tb, test_mesh_2d(10, 10))
    T = ScalarField(m)
    initialise!(m, T, (x, y, z) -> sin(pi*x))
    bcs = bind_patches((T=[Dirichlet(:left, 0.0), Dirichlet(:right, 0.0), Zerogradient(:bottom), Zerogradient(:top)],), m).T
    eqn = Equation(Time(T) - Laplacian(ConstantScalar(0.1), T) == 0; name=:T, mesh=m, bcs,
        schemes=Schemes(time=Euler(), laplacian=Corrected()), solver=cn_tight(Cg()), runtime)
    foreach(_ -> solve!(eqn), 1:3)
    host_cells(tb, m, T)
end

@testset "standalone equation: Euler step from its runtime" begin
    T = on_backend(standalone_heat; rtol=1e-8)
    @test 0 < maximum(T) < 1 # three steps of decay
    TB.name === :cpu && @test_throws ArgumentError standalone_heat(TB; runtime=nothing) # no time step: not Inf
end

# face-flux Courant rates ½Σ|φf|/V count boundary faces: a uniform flow along x gives |U|/Δx in every cell, as ConvectiveCo
@testset "face-flux Courant rate: $name" for name ∈ (:film, :interface)
    model, config = ts_case(0.01, 2.0)
    phif, hf, alpha = FaceScalarField(TS_MESH), FaceScalarField(TS_MESH), ScalarField(TS_MESH)
    (; normal, area) = TS_MESH.faces
    phif.values .= 2 .* abs.(getindex.(normal, 1)) .* area
    hf.values .= 1
    alpha.values .= 0.5
    c = name === :film ? FilmCo(phif, hf, 1e-6) : InterfaceCo(alpha, phif)
    rate = similar(alpha.values)
    courant_rate!(rate, c, model, config)
    @test all(≈(20.0), gather_cells(TB, TS_MESH, rate))
    courant_rate!(rate, ConvectiveCo(), model, config)
    @test all(≈(20.0), gather_cells(TB, TS_MESH, rate))
end

# the step of the implicit turbulence equations under local time stepping: min, mean or max over all ranks
@testset "local time stepping, turbulence_dt = :$rule" for (rule, f) ∈ ((:min, minimum), (:mean, x -> sum(x)/length(x)),
        (:max, maximum))
    model, config = ts_case(lts(rule), (x, y, z) -> SVector(1 + 20x*y, 0.0, 0.0))
    ctrl = TimeStepControl(CO, model, config; explicit=true)
    update_time_step!(ctrl, model, config, 5)
    c = gather_cells(TB, TS_MESH, cell_time_step(ctrl))
    @test time_step(ctrl) ≈ minimum(c) && minimum(c) < maximum(c)
    @test terms_dt(ctrl, model.domain) ≈ f(c)
end

if TB.name === :cpu
    @testset "time-step control: host checks" begin
        model, config = ts_case(0.01, 2.0)
        quiet = TimeStepControl(CO, model, config; monitor=false)
        update_time_step!(quiet, model, config, 2)
        @test only(courant_numbers(quiet)) == 0 # fixed dt, not monitored: not evaluated
        model, config = ts_case(lts(), 2.0)
        @test_throws ArgumentError TimeStepControl(CO, model, config) # implicit
        @test_throws ArgumentError TimeStepControl((ConvectiveCo(), UniformRate(1.0)), model, config; explicit=true)
        @test isnothing(Runtime(iterations=1, dt=1e-3).mode)
        @test_throws UndefKeywordError Adaptive(max_courant=0.5)
        # steady runs: an integer counter, no mode
        steady(mode) = ((m, c) = ts_case(mode, 2.0; time=Steady()); check_steady_runtime(m, c.runtime))
        @test_logs steady(1)
        @test_logs (:warn, r"iteration counter") steady(0.5)
        @test_throws ArgumentError steady(adaptive())
    end

    @testset "Clock and StepData" begin
        c = Clock(Float32; time=1, dt=0.5)
        @test c isa Clock{Float32} && c.step == 0 && c.taken == 0 && c.pass == 1
        s = StepData(c)
        @test isbits(s) && s.rdt == 2f0 && s.time == 1f0 && s.t_eval == s.time && s.history == c.history == 0
        @test StepData(Clock()).rdt == 0.0
        # a bound gradient evaluates time-dependent boundary values at the region clock
        mesh = test_mesh_2d(6, 6)
        phi = ScalarField(mesh)
        bcs = bind_patches((phi=[DirichletFunction(:left, (x, t, i) -> 3t), Zerogradient(:right),
            Zerogradient(:bottom), Zerogradient(:top)],), mesh).phi
        left = mesh.boundaries[boundary_index(mesh.boundaries, :left)].IDs_range
        region = Region(:main, mesh, Clock(), (; phi), nothing)
        g = Grad(phi; region, bcs)
        @test g.clock === region.clock && g.mesh === mesh
        for t ∈ (0.5, 2.0)
            region.clock.time = t
            grad!(g)
            @test all(==(3t), g.buffer.values[left])
        end
    end
end

# NEW SECTION: Crank-Nicolson and BDF2 order 2 (off the CPU, the coarsest run equals serial)
# 1-D conduction, zero-gradient ends: cos(πx) is an exact eigenvector of the cell-centred Laplacian, so
# T = 1 + cos(πx)exp(λₕt) is the exact semi-discrete solution
const HEAT = test_mesh_2d(20, 1; lengths=(1.0, 0.1))
const HEAT_λ = -(2 - 2cos(pi/20))*20^2
heat0(x, y, z) = 1 + cos(pi*x)

function heat(tb, dt, scheme; tend=0.05)
    m = backend_mesh(tb, HEAT)
    model = Physics(time=Transient(), material=ConductingSolid(rho=1.0, cp=1.0, kappa=1.0), energy=Conduction(), domain=m)
    config = Configuration(solvers=(T=cn_tight(Cg()),), schemes=(T=Schemes(),), time=scheme,
        boundaries=(T=patch_bcs(HEAT, Zerogradient),), initial=(T=x -> heat0(x...),))
    sim = run!(Simulation(model, config; runtime=Runtime(; iterations=round(Int, tend/dt), dt), output=nothing))
    host_cells(tb, m, sim[:T])
end

@testset "$scheme conduction: decay rate and order" for scheme ∈ (CrankNicolson(), GeneralizedAlpha(0.5), BDF2())
    T1 = on_backend(tb -> heat(tb, 0.005, scheme); rtol=1e-8)
    if TB.name === :cpu
        xc = [c[1] for c ∈ HEAT.cells.centre]
        exact = 1 .+ cos.(pi .* xc) .* exp(HEAT_λ*0.05)
        T2 = heat(TB, 0.0025, scheme)
        @test cn_order([maximum(abs.(T .- exact)) for T ∈ (T1, T2)]) ≈ 2 atol=0.1
        # the amplitude decays as exp(λₕ t_eff): t_eff/t is 2 if a step advances by 2Δt
        amp = sum((T2 .- 1) .* cos.(pi .* xc))/sum(cos.(pi .* xc).^2)
        @test log(amp)/(HEAT_λ*0.05) ≈ 1 atol=1e-3
    end
end

# a linear problem: after the backward-Euler first step, the midpoint step and its advance to tⁿ⁺¹ are the trapezoidal rule
TB.name === :cpu && @testset "CrankNicolson conduction is the trapezoidal rule" begin
    xc = [c[1] for c ∈ HEAT.cells.centre]
    z = HEAT_λ*0.005
    @test heat(TB, 0.005, CrankNicolson()) ≈ 1 .+ cos.(pi .* xc) .* ((1 + z/2)/(1 - z/2))^9/(1 - z) rtol=1e-10
end

# PISO shear wave u = sin(2πy) between walls, k-omega (ν_t extrapolated to tⁿ⁺¹), steps dt/2, dt, 3dt/2, ... (weights
# from the step history) and a bottom wall moving as sin(2πt) (boundary values at the stage time)
const SW = test_mesh_2d(2, 20; lengths=(0.1, 1.0))
sw_u0(x, y, z) = SVector(sin(2pi*y), 0.0, 0.0)
sw_k0(x, y, z) = 1e-2*(1 + 0.5cos(2pi*y))
sw_w0(x, y, z) = 5.0*(1 + 0.3sin(2pi*y))
sw_wall(x, t, i) = SVector(sin(2pi*t), 0.0, 0.0)

function sw_case(tb, dt, scheme; n=round(Int, 1.2/dt))
    m = backend_mesh(tb, SW)
    model = Physics(time=Transient(), flow=Incompressible(), material=Newtonian(nu=1e-3), turbulence=KOmega(), domain=m)
    zg = patch_bcs(SW, Zerogradient)
    boundaries = (U=[Zerogradient(:left), Zerogradient(:right), DirichletFunction(:bottom, sw_wall), Dirichlet(:top, [0.0, 0.0, 0.0])],
        p=zg, k=zg, omega=zg, nut=zg)
    config = Configuration(; algorithm=PISO(pref=0.0), time=scheme, boundaries,
        solvers=(U=cn_tight(Bicgstab()), p=cn_tight(Cg()), k=cn_tight(Bicgstab()), omega=cn_tight(Bicgstab())),
        schemes=(U=Schemes(), p=Schemes(), k=Schemes(), omega=Schemes()),
        initial=(U=x -> sw_u0(x...), p=0.0, k=x -> sw_k0(x...), omega=x -> sw_w0(x...)))
    model, config, (runtime=Runtime(iterations=n, dt=Steps(dt)), output=nothing)
end

shear_wave(tb, dt, scheme) = (sim = run!(bound(sw_case(tb, dt, scheme))); host_cells(tb, sim.region.domain, sim[:U])) # from nut = 0

# the midpoint form loses some order across the abrupt step changes of Steps(dt) (ratios 2, 1.5, ...)
@testset "$scheme PISO: k-omega, variable steps, moving wall" for (scheme, order) ∈ on_device(((CrankNicolson(), 1.8), (BDF2(), 1.9)), 1)
    U1 = on_backend(tb -> shear_wave(tb, 0.05, scheme); rtol=1e-6)
    if TB.name === :cpu
        @test self_order(U1, shear_wave(TB, 0.025, scheme), shear_wave(TB, 0.0125, scheme)) > order
        # a second run! continues the prediction with the step history of the first (k-omega lag copies included)
        full = run!(bound(sw_case(TB, 0.05, scheme; n=8)))
        sim = bound(sw_case(TB, 0.05, scheme; n=8))
        start_run!(sim); foreach(_ -> step!(sim), 1:4); finish!(sim)
        @test run!(sim).clock.history == XCALibre.Discretise.history_levels(scheme)
        @test sim[:U].x.values == full[:U].x.values && sim[:k].values == full[:k].values
        @test rebind!(sim, sim.region.domain).clock.history == 0
    end
end

# PISO, advected Taylor-Green vortex in a periodic box: convection and pressure coupling (the face flux predicted to
# tⁿ⁺¹ and ddt_correction!), constant and varying steps; both end at t = 0.24
const TG = test_mesh_2d(24, 24)
function tgv(tb, dt, scheme, steps)
    pairs = [(:left, :right), (:bottom, :top)]
    m = backend_mesh(tb, TG; periodic_patches=pairs)
    pp = [Periodic(a, b) for (a, b) ∈ pairs]
    model = Physics(time=Transient(), flow=Incompressible(), material=Newtonian(nu=0.01), domain=m)
    config = Configuration(algorithm=PISO(pref=0.0), time=scheme, solvers=(U=cn_tight(Bicgstab()), p=cn_tight(Cg())),
        schemes=(U=Schemes(), p=Schemes()), boundaries=(U=pp, p=pp),
        initial=(U=x -> SVector(1 - cos(2pi*x[1])*sin(2pi*x[2]), 0.5 + sin(2pi*x[1])*cos(2pi*x[2]), 0.0), p=0.0))
    sim = run!(Simulation(model, config; runtime=Runtime(iterations=round(Int, 0.24/dt), dt=steps ? Steps(dt) : dt),
        output=nothing))
    host_cells(tb, m, sim[:U]), host_cells(tb, m, sim[:p])
end

# CrankNicolson p reaches order 1.26 only under varying steps (journal); it is run at constant steps
@testset "$scheme PISO: advected Taylor-Green vortex, $(steps ? "varying" : "constant") steps" for (scheme, steps) ∈
        on_device(((CrankNicolson(), false), (GeneralizedAlpha(0.5), false), (BDF2(), false), (BDF2(), true)), 4)
    r1 = on_backend(tb -> tgv(tb, 0.04, scheme, steps); rtol=1e-6)
    if TB.name === :cpu
        # levels Δt/2, Δt/4, Δt/8: the pair (Δt, Δt/2) is pre-asymptotic for BDF2 U at constant steps (1.89, then 1.94)
        r = [tgv(TB, dt, scheme, steps) for dt ∈ (0.02, 0.01, 0.005)]
        for k ∈ 1:2 # U, p
            @test self_order((x[k] for x ∈ r)...) > 1.9
        end
    end
end

# PISO, impulsively started lid-driven cavity on a parallelogram mesh (skew 45°): bounded, and after the cold start the
# pressure does not alternate from step to step (‖pⁿ⁺¹ - 2pⁿ + pⁿ⁻¹‖ against ‖pⁿ⁺¹ - pⁿ⁻¹‖)
const CAVITY = test_mesh_2d(20, 20; skew=1.0)
function cavity(tb, scheme; n=100)
    m = backend_mesh(tb, CAVITY)
    model = Physics(time=Transient(), flow=Incompressible(), material=Newtonian(nu=1e-3), domain=m)
    walls = (:left, :right, :bottom)
    boundaries = (U=[(Wall(w, [0.0, 0, 0]) for w ∈ walls)..., Dirichlet(:top, [1.0, 0, 0])], p=[Wall(w) for w ∈ (walls..., :top)])
    config = Configuration(; algorithm=PISO(pref=0.0), time=scheme, solvers=(U=cn_tight(Bicgstab()), p=cn_tight(Cg())),
        schemes=(U=Schemes(divergence=LUST()), p=Schemes()), boundaries, initial=(U=[0.0, 0, 0], p=0.0))
    sim = start_run!(Simulation(model, config; runtime=Runtime(iterations=n, dt=0.01), output=nothing))
    p = [begin step!(sim); host_cells(tb, m, sim[:p]) end for _ ∈ 1:n]
    finish!(sim)
    alternation = maximum(norm(p[i+1] - 2p[i] + p[i-1])/norm(p[i+1] - p[i-1]) for i ∈ 10:n-1)
    host_cells(tb, m, sim[:U]), p[end], [alternation]
end

@testset "PISO $scheme: skewed impulsive cavity, bounded, no alternating pressure" for scheme ∈
        on_device((BDF2(), CrankNicolson(), GeneralizedAlpha(0.5)), ())
    U, p, alternation = on_backend(tb -> cavity(tb, scheme); rtol=1e-6)
    @test maximum(u -> abs(u[1]), U) < 0.7 && maximum(abs, p) < 1.0 && only(alternation) < 2
end

TB.name === :cpu && @testset "old levels: made when asked, one per field" begin
    steady = bound(incompressible(TB; iterations=1))
    @test isempty(steady.levels.levels) && isempty(steady.region.old_levels) && isnothing(steady.algorithm.U_eqn.ddt)
    @test isempty(bound(compressible(TB; iterations=1, transient=false)).region.old_levels) # energy rates
    model, config, kw = incompressible(TB; iterations=1, transient=true)
    euler = Simulation(model, config; kw...) # ddt_correction! asks for old(U) and old(mdotf), nothing is predicted
    @test length(euler.levels.levels) == 2 && all(l -> isnothing(l.predictor), euler.levels.levels)
    cn = bound(sw_case(TB, 0.05, CrankNicolson(); n=1))
    m0 = cn.algorithm.U_eqn.ddt.m0
    @test only(first(only(l.old for l ∈ cn.levels.levels if first(l.src) === cn.algorithm.mdotf.values))) === only(m0).values
    # BDF2: the Time term of k reads two levels, shifted with k (a predicted field) in its one pass
    bdf = bound(sw_case(TB, 0.05, BDF2(); n=1))
    k, old = bdf[:k], XCALibre.Simulate.old
    @test first(bdf.algorithm.models).k_eqn.old === (old(bdf.region, k), old(bdf.region, k, 2))
    @test all(map(===, only(only(l.old for l ∈ bdf.levels.levels if first(l.src) === k.values)),
        (old(bdf.region, k).values, old(bdf.region, k, 2).values)))
end

const STORE = test_mesh_2d(4, 1)
# the store predicts a field φ(t) given at t⁰, t¹ (Δt = 1) to t² (Δt = r) under its check; the levels φ⁰, φ¹ and φ² = φ(1 + r)
function predicted_level(f, range, φ; r=0.5)
    region = Region(:main, STORE, Clock(), (;), nothing)
    l = XCALibre.Driver.OldLevel(region, f; predictor=XCALibre.Discretise.LinearExtrapolation(),
        check=XCALibre.Driver._check(f, range))
    f.values .= φ(0); XCALibre.Driver.shift!(l, nothing, 1.0, true)
    f.values .= φ(1); XCALibre.Driver.shift!(l, l.predictor, r, false)
    Array(f.values), Array(XCALibre.Simulate.old(region, f).values), φ(1 + r)
end

TB.name === :cpu && @testset "predicted levels: the sign check keeps ω where it would reach zero" begin
    ω, ω1, _ = predicted_level(ScalarField(STORE), nothing, t -> 2.0 - t; r=1.0)
    @test all(==(1.0), ω) && all(==(1.0), ω1)
end

TB.name === :cpu && @testset "predicted levels: exact for linear $name across zero" for (name, f, bounds) ∈
        (("signed scalar, range=(-Inf, Inf)", ScalarField(STORE), (-Inf, Inf)), ("mass flux, declared signed by the flow", FaceScalarField(STORE), (-Inf, Inf)))
    x = collect(range(-1.0, 1.0; length=length(f.values)))
    φ, _, exact = predicted_level(f, bounds, t -> x .- 0.8t)
    @test any(<(0), exact .* (x .- 0.8))
    @test φ ≈ exact atol=1e-14
end

TB.name === :cpu && @testset "advanced levels: the sign check keeps k at tⁿ⁺ᵅᶠ where the advance would make it negative" begin
    region = Region(:main, STORE, Clock(), (;), nothing)
    k = ScalarField(STORE)
    l = XCALibre.Driver.OldLevel(region, k; check=XCALibre.Driver._check(k, nothing))
    k.values .= 1.0; XCALibre.Driver.shift!(l, nothing, 1.0, true)
    k.values .= 0.3; XCALibre.Driver.advance!(l, 0.5) # 1 + (0.3 - 1)/0.5 < 0
    @test all(==(0.3), k.values)
    k.values .= 0.8; XCALibre.Driver.advance!(l, 0.5)
    @test all(≈(0.6), k.values)
end

# NEW SECTION: godunov! local time stepping (cell time steps in the explicit stages)
godunov_lts(tb) = (sim = run!(bound(godunov(tb; iterations=10, dt=lts()))); host_cells(tb, sim.region.domain, sim[:rho]))

@testset "godunov! local time stepping" begin
    rho = on_backend(godunov_lts; rtol=1e-8)
    @test all(isfinite, rho) && all(>(0), rho)
end

# the MUSCL face states read gradients limited as their fields: p, and ρ (no schemes of its own), with the limiter of p
@testset "godunov! reconstruction gradients take the limiter of p" begin
    sim = bound(godunov(TB; iterations=1, plimiter=MFaceBased()))
    @test sim.algorithm.gradP.limiter isa MFaceBased && sim.algorithm.gradRho.limiter isa MFaceBased
end

# the diffusive rate reads ν + ν_t of the current cells, the initial ones at the first time step
@testset "godunov! diffusive time step reads ν + ν_t" begin
    sim = bound(godunov(TB; iterations=1, turbulence=KOmegaSST()))
    nu_eff = only(sim.algorithm.dt_control.criteria).nu_eff
    @test nu_eff.nut === sim[:nut] && nu_eff.nu[1] == 1e-5
end

# NEW SECTION: cpiso! Crank-Nicolson and BDF2 on the CPU and GPU (cpiso! is not distributed_ready: refused on MPI)
# acoustic standing wave in a periodic strip, acoustic Courant number 0.5; outer loops make the time terms' density that
# of the state equation at the new level. U, p and T scaled by their amplitudes
const AC = test_mesh_2d(64, 2; lengths=(1.0, 2/64))
ac_p0(x, y, z) = 101325.0*(1 + 0.01cos(2pi*x))
const AC_DT, AC_TEND = 2.2e-5, 32*2.2e-5

function acoustic(tb, dt, scheme, outer_loops, energy=SensibleEnthalpy)
    m = backend_mesh(tb, AC)
    pp = [Periodic(:left, :right), Periodic(:bottom, :top)]
    model = Physics(time=Transient(), flow=Compressible(), material=IdealGas(nu=1e-3, cp=1005.0, gamma=1.4),
        energy=energy(Tref=0.0), domain=m)
    config = Configuration(time=scheme, solvers=(U=cn_tight(Bicgstab()), p=cn_tight(Bicgstab()), he=cn_tight(Bicgstab())),
        schemes=(U=Schemes(), p=Schemes(), he=Schemes()), boundaries=(U=pp, p=pp, he=pp),
        initial=(U=[0.0, 0.0, 0.0], p=x -> ac_p0(x...), T=300.0))
    sim = run!(Simulation(model, config; runtime=Runtime(; iterations=round(Int, AC_TEND/dt), dt, outer_loops), output=nothing))
    [SVector(u/2.5, (p - 101325.0)/1013.25, (T - 300.0)/0.86) for (u, p, T) ∈ zip(gather_cells(tb, m, sim[:U].x.values),
        gather_cells(tb, m, sim[:p].values), gather_cells(tb, m, sim[:T].values))]
end

# energy before pressure leaves an O(1) coupling error at outer_loops = 2 (each pass cuts it by (γ-1)/γ), so the order
# is measured against the coupled Δt/4 run of outer_loops = 8; InternalEnergy has no dp/dt (order 1.7-1.8)
const AC_COUPLED = Dict()
if TB.name !== :mpi
    @testset "$scheme cpiso! $energy: acoustic wave, outer_loops = $outer" for (scheme, energy, outer) ∈
            on_device([[(s, e, o) for s ∈ (CrankNicolson(), BDF2()) for (e, o) ∈ ((SensibleEnthalpy, 8), (SensibleEnthalpy, 2), (InternalEnergy, 3))];
                (GeneralizedAlpha(0.5), SensibleEnthalpy, 8)], 2)
        r1 = on_backend(tb -> acoustic(tb, AC_DT, scheme, outer, energy); rtol=1e-8)
        if TB.name === :cpu
            lagging = energy === SensibleEnthalpy && outer == 2
            r2 = acoustic(TB, AC_DT/2, scheme, outer, energy)
            r4 = lagging ? AC_COUPLED[(scheme, energy)] : acoustic(TB, AC_DT/4, scheme, outer, energy)
            outer == 8 && (AC_COUPLED[(scheme, energy)] = r4)
            for k ∈ 1:3 # U, p, T
                u1, u2, u4 = (map(x -> x[k], r) for r ∈ (r1, r2, r4))
                o = lagging ? cn_order([maxdiff(u1, u4), maxdiff(u2, u4)]) : self_order(u1, u2, u4)
                # midpoint T (and CN p with dp/dt): the pressure equation's old mass ψⁿpⁿ is not continuity's ρⁿ, an O(Δt²)
                # defect per step (theme 4 of 8b)
                midpoint = scheme isa XCALibre.Discretise.AlphaScheme && (k == 3 || k == 2 && scheme isa CrankNicolson && energy === SensibleEnthalpy)
                @test o > 1.9 broken=lagging || midpoint
            end
        end
    end
end

# Time: the dt-mode contract of TimeStepControl on every backend; Crank-Nicolson order 2 (conduction, PISO with
# k-omega, variable steps and a moving wall, cpiso! acoustics) and godunov! local time stepping, off the CPU equal to
# serial; Clock, Runtime forms, steady checks and set-up errors on the CPU.
include(joinpath(@__DIR__, "common.jl"))
include(joinpath(@__DIR__, "cases.jl"))
import XCALibre.Solvers: TimeStepControl, ConvectiveCo, CourantCriterion, TimeStepLimit, courant_rate!, max_time_step,
    target_courant, update_time_step!, time_step, cell_time_step, courant_numbers, update_dt!, set_time_step!,
    check_steady_runtime, terms_dt, FilmCo, InterfaceCo
import XCALibre.Solve: AbstractTimeStepping, initial_time_step

cn_tight(solver) = SolverSetup(solver=solver, preconditioner=Jacobi(), convergence=1e-12, relax=1.0, rtol=1e-12, atol=1e-15)
cn_order(e) = log2(e[1]/e[2])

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
    model = Physics(time=time, fluid=Fluid{Incompressible}(nu=1e-3), turbulence=RANS{Laminar}(),
        energy=Energy{Isothermal}(), domain=TS_MESH)
    initialise!(model.momentum.U, U isa Number ? [U, 0.0, 0.0] : U)
    config = Configuration(solvers=(;), schemes=(;), boundaries=(;), hardware=backend_hardware(TB),
        runtime=Runtime(iterations=1, write_interval=-1, time_step=mode))
    model, config
end

adaptive(; kw...) = AdaptiveTimeStepping(; dt=0.01, maxCo=1.0, kw...)
lts(rule=:min) = LocalTimeStepping(maxCo=0.5, startCo=0.1, ramp=4, turbulence_dt=rule)
const CO = (ConvectiveCo(),)

# mode, criteria, keywords, |U|, iteration, then the expected dt and Courant numbers (at the dt before the update)
const TS_ROWS = [
    ("fixed", 0.01, CO, (;), 2.0, 2, 0.01, (0.2,)),
    ("adaptive: growth clamped", adaptive(minShrink=0.5), CO, (;), 2.0, 2, 0.012, (0.2,)),
    ("adaptive: shrink clamped", adaptive(minShrink=0.5), CO, (;), 200.0, 2, 0.005, (20.0,)),
    ("adaptive, explicit: never above the stability limit", adaptive(minShrink=0.5), CO, (explicit=true,), 200.0, 2,
        1/2000, (20.0,)),
    ("adaptive: most restrictive criterion, each at its target", adaptive(maxAlphaCo=0.1, maxGrow=10.0),
        (ConvectiveCo(), UniformRate(5.0)), (;), 2.0, 2, 0.02, (0.2, 0.05)),
    ("fixed with a limit", 0.01, CO, (limits=(FixedBound(0.004),),), 2.0, 2, 0.004, (0.08,)),
    ("adaptive with a limit", adaptive(maxGrow=10.0), CO, (limits=(FixedBound(0.03),),), 2.0, 2, 0.03, (0.2,)),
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
function standalone_heat(tb; runtime=Runtime(iterations=1, write_interval=-1, time_step=0.01))
    m = backend_mesh(tb, test_mesh_2d(10, 10))
    T = ScalarField(m)
    initialise!(T, (x, y, z) -> sin(pi*x))
    bcs = assign(region=m, (T=[Dirichlet(:left, 0.0), Dirichlet(:right, 0.0), Zerogradient(:bottom), Zerogradient(:top)],)).T
    eqn = Equation(Time(T) - Laplacian(ConstantScalar(0.1), T) == 0; name=:T, mesh=m, bcs,
        schemes=Schemes(time=Euler, laplacian=Linear), solver=cn_tight(Cg()), runtime)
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
        @test Runtime(iterations=1, write_interval=-1, time_step=1).dt[1] === 1.0
        @test isnothing(Runtime(iterations=1, write_interval=-1, time_step=1e-3).mode)
        @test_throws UndefKeywordError AdaptiveTimeStepping(maxCo=0.5)
        @test_throws ArgumentError Runtime(iterations=1, write_interval=-1, time_step=1e-3,
            adaptive=AdaptiveTimeStepping(dt=1e-3))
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
        bcs = assign(region=mesh, (phi=[DirichletFunction(:left, (x, t, i) -> 3t), Zerogradient(:right),
            Zerogradient(:bottom), Zerogradient(:top)],)).phi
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

# NEW SECTION: Crank-Nicolson order 2 (off the CPU, the coarsest run equals serial)
# 1-D conduction, zero-gradient ends: cos(πx) is an exact eigenvector of the cell-centred Laplacian, so
# T = 1 + cos(πx)exp(λₕt) is the exact semi-discrete solution
const HEAT = test_mesh_2d(20, 1; lengths=(1.0, 0.1))
const HEAT_λ = -(2 - 2cos(pi/20))*20^2
heat0(x, y, z) = 1 + cos(pi*x)

function heat(tb, dt; tend=0.05)
    m = backend_mesh(tb, HEAT)
    model = Physics(time=Transient(), solid=Solid{Uniform}(k=1.0, rho=1.0, cp=1.0), energy=Energy{Conduction}(), domain=m)
    config = Configuration(solvers=cn_tight(Cg()), schemes=Schemes(time=CrankNicolson), hardware=backend_hardware(tb),
        boundaries=assign(region=m, (T=patch_bcs(HEAT, Zerogradient),)),
        runtime=Runtime(iterations=round(Int, tend/dt), write_interval=-1, time_step=dt))
    initialise!(model.energy.T, heat0)
    run!(Simulation(model, config))
    host_cells(tb, m, model.energy.T)
end

@testset "Crank-Nicolson conduction: decay rate and order" begin
    T1 = on_backend(tb -> heat(tb, 0.005); rtol=1e-8)
    if TB.name === :cpu
        xc = [c[1] for c ∈ HEAT.cells.centre]
        exact = 1 .+ cos.(pi .* xc) .* exp(HEAT_λ*0.05)
        T2 = heat(TB, 0.0025)
        @test cn_order([maximum(abs.(T .- exact)) for T ∈ (T1, T2)]) ≈ 2 atol=0.1
        # the amplitude decays as exp(λₕ t_eff): t_eff/t is 2 if a step advances by 2Δt
        amp = sum((T2 .- 1) .* cos.(pi .* xc))/sum(cos.(pi .* xc).^2)
        @test log(amp)/(HEAT_λ*0.05) ≈ 1 atol=1e-3
    end
end

# PISO shear wave u = sin(2πy) between walls, k-omega (ν_t extrapolated to tⁿ⁺¹), steps dt/2, dt, 3dt/2, ... (weights
# from the step history) and a bottom wall moving as sin(2πt) (boundary values at the stage time)
const SW = test_mesh_2d(2, 20; lengths=(0.1, 1.0))
sw_u0(x, y, z) = SVector(sin(2pi*y), 0.0, 0.0)
sw_k0(x, y, z) = 1e-2*(1 + 0.5cos(2pi*y))
sw_w0(x, y, z) = 5.0*(1 + 0.3sin(2pi*y))
sw_wall(x, t, i) = SVector(sin(2pi*t), 0.0, 0.0)

function sw_case(tb, dt; n=round(Int, 1.2/dt), ptime=CrankNicolson)
    m = backend_mesh(tb, SW)
    model = Physics(time=Transient(), fluid=Fluid{Incompressible}(nu=1e-3), turbulence=RANS{KOmega}(),
        energy=Energy{Isothermal}(), domain=m)
    zg = patch_bcs(SW, Zerogradient)
    bcs = (U=[Zerogradient(:left), Zerogradient(:right), DirichletFunction(:bottom, sw_wall), Dirichlet(:top, [0.0, 0.0, 0.0])],
        p=zg, k=zg, omega=zg, nut=zg)
    cn = Schemes(time=CrankNicolson)
    config = Configuration(solvers=(U=cn_tight(Bicgstab()), p=cn_tight(Cg()), k=cn_tight(Bicgstab()), omega=cn_tight(Bicgstab())),
        schemes=(U=cn, p=Schemes(time=ptime), k=cn, omega=cn), hardware=backend_hardware(tb), boundaries=assign(region=m, bcs),
        runtime=Runtime(iterations=n, write_interval=-1, time_step=Steps(dt)))
    initialise!(model.momentum.U, sw_u0)
    initialise!(model.momentum.p, 0.0)
    initialise!(model.turbulence.k, sw_k0)
    initialise!(model.turbulence.omega, sw_w0)
    model, config
end

function shear_wave(tb, dt)
    model, config = sw_case(tb, dt)
    run!(Simulation(model, config; pref=0.0)) # from nut = 0
    host_cells(tb, model.domain, model.momentum.U)
end

@testset "Crank-Nicolson PISO: k-omega, variable steps, moving wall" begin
    U1 = on_backend(tb -> shear_wave(tb, 0.05); rtol=1e-6)
    if TB.name === :cpu
        ref = shear_wave(TB, 0.05/16)
        o = cn_order([maxdiff(U, ref) for U ∈ (U1, shear_wave(TB, 0.025))])
        @test o > 1.85
        # a second run! continues the prediction with the step history of the first (k-omega lag copies included)
        full = run!(Simulation(sw_case(TB, 0.05; n=8)...; pref=0.0))
        sim = Simulation(sw_case(TB, 0.05; n=8)...; pref=0.0)
        start_run!(sim); foreach(_ -> step!(sim), 1:4); finish!(sim)
        @test run!(sim).clock.history == 1 && sim[:U].x.values == full[:U].x.values && sim[:k].values == full[:k].values
        @test rebind!(sim, sim.region.domain).clock.history == 0
        # all stages share one time level
        @test_throws ArgumentError run!(Simulation(sw_case(TB, 0.01; n=1, ptime=Euler)...; pref=0.0))
    end
end

TB.name === :cpu && @testset "old levels: made when asked, one per field" begin
    steady = Simulation(incompressible(TB; iterations=1)[1:2]...)
    @test isempty(steady.levels.levels) && isempty(steady.region.old_levels) && isnothing(steady.algorithm.U_eqn.ddt)
    @test isempty(Simulation(compressible(TB; iterations=1, transient=false)[1:2]...).region.old_levels) # energy rates
    model, config, kw = incompressible(TB; iterations=1, transient=true)
    euler = Simulation(model, config; kw...) # ddt_correction! asks for old(U) and old(mdotf), nothing is predicted
    @test length(euler.levels.levels) == 2 && all(l -> isnothing(l.predictor), euler.levels.levels)
    cn = Simulation(sw_case(TB, 0.05; n=1)...; pref=0.0)
    m0 = cn.algorithm.U_eqn.ddt.m0
    @test first(only(l.old for l ∈ cn.levels.levels if first(l.src) === cn.algorithm.mdotf.values)) === m0.values
end

# NEW SECTION: godunov! local time stepping (cell time steps in the explicit stages)
function godunov_lts(tb)
    model, config, kw = godunov(tb; iterations=10, time_step=lts())
    run!(Simulation(model, config; kw...))
    host_cells(tb, model.domain, model.fluid.rho)
end

@testset "godunov! local time stepping" begin
    rho = on_backend(godunov_lts; rtol=1e-8)
    @test all(isfinite, rho) && all(>(0), rho)
end

# the MUSCL face states read gradients limited as their fields: p, and ρ (no schemes of its own), with the limiter of p
@testset "godunov! reconstruction gradients take the limiter of p" begin
    sim = Simulation(godunov(TB; iterations=1, plimiter=MFaceBased())[1:2]...)
    @test sim.algorithm.gradP.limiter isa MFaceBased && sim.algorithm.gradRho.limiter isa MFaceBased
end

# the diffusive rate reads ν + ν_t of the current cells, the initial ones at the first time step
@testset "godunov! diffusive time step reads ν + ν_t" begin
    model, config, kw = godunov(TB; iterations=1, turbulence=RANS{KOmegaSST}(walls=(:bottom,)))
    nu_eff = only(Simulation(model, config; kw...).algorithm.dt_control.criteria).nu_eff
    @test nu_eff.nut === model.turbulence.nut && nu_eff.nu[1] == 1e-5
end

# NEW SECTION: cpiso! Crank-Nicolson, last (no distributed path; serial results are keyed by call order)
# acoustic standing wave in a periodic strip, acoustic Courant number 0.5; outer loops make the density of the time
# terms that of the state equation at the new time level. U, p and T scaled by their amplitudes
const AC = test_mesh_2d(64, 2; lengths=(1.0, 2/64))
ac_p0(x, y, z) = 101325.0*(1 + 0.01cos(2pi*x))
const AC_DT, AC_TEND = 2.2e-5, 32*2.2e-5

function acoustic(tb, dt)
    m = backend_mesh(tb, AC)
    pp = [construct_periodic(AC, tb.hardware.backend, :left, :right)..., construct_periodic(AC, tb.hardware.backend, :bottom, :top)...]
    model = Physics(time=Transient(), fluid=Fluid{Compressible}(nu=1e-3, cp=1005.0, gamma=1.4, Pr=0.7),
        turbulence=RANS{Laminar}(), energy=Energy{SensibleEnthalpy}(Tref=0.0), domain=m)
    cn = Schemes(time=CrankNicolson)
    config = Configuration(solvers=(U=cn_tight(Bicgstab()), p=cn_tight(Bicgstab()), he=cn_tight(Bicgstab())),
        schemes=(U=cn, p=cn, he=cn), hardware=backend_hardware(tb), boundaries=assign(region=m, (U=pp, p=pp, he=pp)),
        runtime=Runtime(iterations=round(Int, AC_TEND/dt), write_interval=-1, time_step=dt))
    initialise!(model.momentum.U, [0.0, 0.0, 0.0])
    initialise!(model.momentum.p, ac_p0)
    initialise!(model.energy.T, 300.0)
    run!(Simulation(model, config; outer_loops=8))
    [SVector(u/2.5, (p - 101325.0)/1013.25, (T - 300.0)/0.86) for (u, p, T) ∈ zip(gather_cells(tb, m, model.momentum.U.x.values),
        gather_cells(tb, m, model.momentum.p.values), gather_cells(tb, m, model.energy.T.values))]
end

if TB.name !== :mpi
    @testset "Crank-Nicolson cpiso!: acoustic wave" begin
        r1 = on_backend(tb -> acoustic(tb, AC_DT); rtol=1e-8)
        if TB.name === :cpu
            r2, ref = acoustic(TB, AC_DT/2), acoustic(TB, AC_DT/8)
            for k ∈ 1:3 # U, p, T
                o = cn_order([maximum(abs(a[k] - b[k]) for (a, b) ∈ zip(r, ref)) for r ∈ (r1, r2)])
                @test o > 1.9
            end
        end
    end
end

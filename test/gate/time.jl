# Time: dt-mode contract of TimeStepControl on every backend; the design order of every time scheme (conduction, PISO k-omega,
# variable steps, moving wall, cpiso! acoustics, advected Taylor-Green vortex; skewed impulsive cavity bounded), godunov!
# local time stepping, the error estimate and rejected steps of the multi-stage schemes, off the CPU equal to serial; Clock and set-up errors on the CPU.
include(joinpath(@__DIR__, "common.jl"))
include(joinpath(@__DIR__, "cases.jl"))
import XCALibre.Driver: TimeStepControl, ConvectiveCo, FluxCo, CourantCriterion, TimeStepLimit, courant_rate!, max_time_step,
    target_courant, update_time_step!, time_step, cell_time_step, courant_numbers, update_dt!, set_time_step!, terms_dt
import XCALibre.Solvers: faster_phase
import XCALibre.TimeIntegration: AbstractTimeStepping, first_step, marching

cn_tight(solver) = SolverSetup(solver=solver, preconditioner=Jacobi(), rtol=1e-12, atol=1e-15)
cn_order(e) = log2(e[1]/e[2])
# observed order from three levels Δt, Δt/2, Δt/4 (Richardson): no reference solution needed
self_order(u1, u2, u4) = cn_order([maxdiff(u1, u2), maxdiff(u2, u4)])

# criterion with a uniform rate and its own Courant target, a fixed dt bound, prescribed steps: the extension points
struct UniformRate <: CourantCriterion
    rate::Float64
    target::Float64
end
courant_rate!(rate, c::UniformRate, model) = (rate .= c.rate; nothing)
target_courant(c::UniformRate, adaptive) = c.target

struct FixedBound <: TimeStepLimit
    dt::Float64
end
max_time_step(l::FixedBound, model) = l.dt

# steps dt/2, dt, 3dt/2, dt/2, ... (mean dt)
struct Steps{F} <: AbstractTimeStepping
    dt::F
end
first_step(s::Steps) = s.dt/2
update_dt!(ctrl, s::Steps, model, iteration) = set_time_step!(ctrl, s.dt/2*mod1(iteration, 3))

# NEW SECTION: dt-mode contract on every backend
# unit square, Δx = 0.1: |U| = 2 gives a convective rate of 20 in every cell
const TS_MESH = backend_mesh(TB, test_mesh_2d(10, 10))

function ts_case(mode, U)
    model = declare(Physics(flow=Incompressible(), material=Newtonian(nu=1e-3), domain=TS_MESH))
    U isa Function ? initialise!(TS_MESH, model.flow.U, U) : initialise!(model.flow.U, U isa Number ? [U, 0.0, 0.0] : U)
    mode isa LocalTimeStepping && return model, (; mode, dt=first_step(mode))
    model, (; mode=last(marching(Transient(dt=mode, iterations=1), nothing)), dt=first_step(mode))
end

adaptive(; kw...) = Adaptive(; initial=0.01, max_courant=1.0, kw...)
lts(rule=:min) = LocalTimeStepping(max_courant=0.5, start_courant=0.1, ramp=4, turbulence_dt=rule)
const UNIT_CO = ConvectiveCo(cell_length!(ScalarField(TS_MESH), TS_MESH, ()))
const CO = (UNIT_CO,)

# mode, criteria, keywords, |U|, iteration, then the expected dt and Courant numbers (at the dt before the update)
const TS_ROWS = [
    ("fixed", 0.01, CO, (;), 2.0, 2, 0.01, (0.2,)),
    ("adaptive: growth clamped", adaptive(min_shrink=0.5), CO, (;), 2.0, 2, 0.012, (0.2,)),
    ("adaptive: shrink clamped", adaptive(min_shrink=0.5), CO, (;), 200.0, 2, 0.005, (20.0,)),
    ("adaptive, explicit: never above the stability limit", adaptive(min_shrink=0.5), CO, (explicit=true,), 200.0, 2,
        1/2000, (20.0,)),
    ("adaptive: most restrictive criterion, each at its target", adaptive(max_grow=10.0),
        (UNIT_CO, UniformRate(5.0, 0.1)), (;), 2.0, 2, 0.02, (0.2, 0.05)),
    ("fixed with a limit", 0.01, CO, (limits=(FixedBound(0.004),),), 2.0, 2, 0.004, (0.08,)),
    ("adaptive with a limit", adaptive(max_grow=10.0), CO, (limits=(FixedBound(0.03),),), 2.0, 2, 0.03, (0.2,)),
    ("user mode", Steps(0.01), CO, (;), 2.0, 3, 0.015, (0.1,)),
    ("local, Courant ramp", lts(), CO, (explicit=true,), 2.0, 3, 0.3/20, (20.0,)), # Co = 0.1 + 0.4·2/4
]

@testset "time-step modes: $name" for (name, mode, criteria, kw, U, it, dt, co) ∈ TS_ROWS
    model, rt = ts_case(mode, U)
    ctrl = TimeStepControl(criteria, model; rt..., kw...)
    ctrl.courant.read = true # as a Courant monitor asks
    @test update_time_step!(ctrl, model, it) === ctrl
    @test all(courant_numbers(ctrl.courant) .≈ co)
    @test time_step(ctrl) ≈ dt
    c = cell_time_step(ctrl, ctrl)
    @test all(≈(dt), c isa Number ? (c,) : gather_cells(TB, TS_MESH, c))
    @test terms_dt(ctrl, model.domain) ≈ dt # the step the Time terms read
    if TB.name === :cpu
        @test (@inferred update_time_step!(ctrl, model, it)) === ctrl
        @test (@allocated update_time_step!(ctrl, model, it)) < 2_048
    end
end

# a standalone transient equation takes the time step of its clock, which stays on the host on every backend
function standalone_heat(tb; clock=Clock(Float64; dt=0.01))
    m = backend_mesh(tb, test_mesh_2d(10, 10))
    T = ScalarField(m)
    initialise!(m, T, (x, y, z) -> sin(pi*x))
    bcs = bind_patches((T=[Dirichlet(:left, 0.0), Dirichlet(:right, 0.0), Zerogradient(:bottom), Zerogradient(:top)],), m).T
    eqn = Equation(Time(T) - Laplacian(ConstantScalar(0.1), T) == 0; name=:T, mesh=m, bcs,
        time=Euler(), schemes=Schemes(laplacian=Corrected()), solver=cn_tight(Cg()), clock)
    foreach(_ -> solve!(eqn), 1:3)
    host_cells(tb, m, T)
end

@testset "standalone equation: Euler step from its clock" begin
    T = on_backend(standalone_heat; rtol=1e-8)
    @test 0 < maximum(T) < 1 # three steps of decay
    TB.name === :cpu && @test_throws ArgumentError standalone_heat(TB; clock=Clock(Float64)) # no time step: not Inf
end

# face-flux Courant rates ½Σ|φf|/V count boundary faces: a uniform flow along x gives |U|/Δx in every cell, as ConvectiveCo
@testset "face-flux Courant rate: $name" for name ∈ (:film, :interface, :phase)
    model, _ = ts_case(0.01, 2.0)
    phif, hf, alpha = FaceScalarField(TS_MESH), FaceScalarField(TS_MESH), ScalarField(TS_MESH)
    (; normal, area) = TS_MESH.faces
    phif.values .= 2 .* abs.(getindex.(normal, 1)) .* area
    hf.values .= 1
    alpha.values .= 0.5
    # the faster phase: the mixture at 1.6 and the grains, half of it, at 0.8 past the fluid
    phase(D) = FluxCo(:phase, @field faster_phase(0.8*phif, 0.4*phif, 0.5*hf, D*$(TS_MESH.face_gDiff)))
    c = name === :film ? FluxCo(:film, @field abs(phif)/max(abs(hf), 1e-6)) :
        name === :interface ? FluxCo(:interface, phif; weight=@field(2*alpha), target=0.5) : phase(0.0)
    rate = similar(alpha.values)
    courant_rate!(rate, c, model)
    @test all(≈(20.0), gather_cells(TB, TS_MESH, rate))
    name === :phase && (courant_rate!(rate, phase(0.1), model); @test minimum(gather_cells(TB, TS_MESH, rate)) ≈ 20 + 0.1*4/0.1^2) # D Σ A/δ/V
    courant_rate!(rate, UNIT_CO, model)
    @test all(≈(20.0), gather_cells(TB, TS_MESH, rate))
end

TB.name === :cpu && @testset "convective Courant number of a mesh one cell thick between Empty patches: the length in its plane" begin
    slab = test_mesh_3d(10, 10, 1) # 0.1 × 0.1 × 1
    model = declare(Physics(flow=Incompressible(), material=Newtonian(nu=1e-3), domain=slab))
    initialise!(model.flow.U, [2.0, 0.0, 0.0])
    U = bind_patches((U=[(n ∈ (:back, :front) ? Empty : Zerogradient)(n) for n ∈ getproperty.(slab.boundaries, :name)],), slab)
    region = Region(:main, slab, Clock(Float64), (;), (; boundaries=U))
    c = XCALibre.Maths.refresh_reads!(region, ConvectiveCo(region))
    @test all(≈(20.0), courant_rate!(similar(slab.cells.volume), c, model))
end

# the step of the implicit turbulence equations under local time stepping: min, mean or max over all ranks
@testset "local time stepping, turbulence_dt = :$rule" for (rule, f) ∈ ((:min, minimum), (:mean, x -> sum(x)/length(x)),
        (:max, maximum))
    model, rt = ts_case(lts(rule), (x, y, z) -> SVector(1 + 20x*y, 0.0, 0.0))
    ctrl = TimeStepControl(CO, model; rt..., explicit=true)
    update_time_step!(ctrl, model, 5)
    c = gather_cells(TB, TS_MESH, cell_time_step(ctrl, ctrl))
    @test time_step(ctrl) ≈ minimum(c) && minimum(c) < maximum(c)
    @test terms_dt(ctrl, model.domain) ≈ f(c)
end

if TB.name === :cpu
    @testset "time-step control: host checks" begin
        model, rt = ts_case(0.01, 2.0)
        quiet = TimeStepControl(CO, model; rt...)
        update_time_step!(quiet, model, 2)
        @test only(courant_numbers(quiet.courant)) == 0 # fixed dt, not monitored: not evaluated
        model, rt = ts_case(lts(), 2.0)
        @test_throws ArgumentError TimeStepControl((UNIT_CO, UniformRate(1.0, 1.0)), model; rt..., explicit=true)
        @test_throws UndefKeywordError Adaptive(max_courant=0.5)
    end

    @testset "Clock and StepData" begin
        c = Clock(Float32; time=1, dt=0.5)
        @test c isa Clock{Float32} && c.step == 0
        s = StepData(c)
        @test isbits(s) && s.rdt == 2f0 && s.time == 1f0 && s.history == c.history == 0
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

# NEW SECTION: design order of the time schemes (off the CPU, the coarsest run equals serial)
# 1-D conduction, zero-gradient ends: cos(πx) is an exact eigenvector of the cell-centred Laplacian, so
# T = HEAT_MEAN + cos(πx)exp(λₕt) is the exact semi-discrete solution
const HEAT = test_mesh_2d(20, 1; lengths=(1.0, 0.1))
const HEAT_λ = -(2 - 2cos(pi/20))*20^2
const HEAT_MEAN = 0.5 # some cells change sign: a solved field keeps its values whatever their sign
heat0(x, y, z) = HEAT_MEAN + cos(pi*x)

function heat(tb, dt, scheme; tend=0.05, kw...)
    sim = run!(heat_sim(tb, dt, scheme; iterations=round(Int, tend/dt), kw...))
    host_cells(tb, sim.region.domain, sim[:T])
end
function heat_sim(tb, dt, scheme; iterations, rho=1.0, cp=1.0, kappa=1.0, grid=HEAT, boundaries=patch_bcs(grid, Zerogradient),
        initial=x -> heat0(x...))
    m = backend_mesh(tb, grid)
    model = Physics(material=ConductingSolid(; rho, cp, kappa), energy=Conduction(), domain=m)
    config = Configuration(solvers=(T=cn_tight(Cg()),), schemes=(T=Schemes(),),
        boundaries=(T=boundaries,), initial=(T=initial,))
    Simulation(model, config; time=Transient(scheme; dt, iterations), output=nothing)
end

@testset "$scheme conduction: decay rate and order" for (scheme, order) ∈ ((CrankNicolson(), 2), (GeneralizedAlpha(0.5), 2),
        (BDF2(), 2), (TRBDF2(), 2), (ESDIRK3(), 3), (ESDIRK4(), 4))
    T1 = on_backend(tb -> heat(tb, 0.005, scheme); rtol=1e-8)
    if TB.name === :cpu
        xc = [c[1] for c ∈ HEAT.cells.centre]
        exact = HEAT_MEAN .+ cos.(pi .* xc) .* exp(HEAT_λ*0.05)
        T2 = heat(TB, 0.0025, scheme)
        @test cn_order([maximum(abs.(T .- exact)) for T ∈ (T1, T2)]) ≈ order atol=0.1
        # the amplitude decays as exp(λₕ t_eff): t_eff/t is 2 if a step advances by 2Δt
        amp = sum((T2 .- HEAT_MEAN) .* cos.(pi .* xc))/sum(cos.(pi .* xc).^2)
        @test log(amp)/(HEAT_λ*0.05) ≈ 1 atol=1e-3
    end
end

# the non-orthogonal part, read at the start of a step, is stiff: a midpoint scheme must not feed it the oscillation in φⁿ
TB.name === :cpu && @testset "$scheme conduction on a skewed mesh: bounded" for scheme ∈ (CrankNicolson(), GeneralizedAlpha(0.9))
    grid = test_mesh_2d(16, 16; skew=1.0)
    sim = run!(heat_sim(TB, 0.01, scheme; iterations=40, grid, boundaries=patch_bcs(grid, b -> Dirichlet(b, 1.0)), initial=2.0))
    @test maximum(T -> abs(T - 1), sim[:T].values) < 0.02
end

# a linear problem: after the backward-Euler first step, the midpoint step and its advance to tⁿ⁺¹ are the trapezoidal rule
TB.name === :cpu && @testset "CrankNicolson conduction is the trapezoidal rule, diffusivity κ/(ρcₚ)" for (rho, cp, kappa) ∈
        ((1.0, 1.0, 1.0), (2.0, 4.0, 4.0))
    xc = [c[1] for c ∈ HEAT.cells.centre]
    z = kappa/(rho*cp)*HEAT_λ*0.005
    @test heat(TB, 0.005, CrankNicolson(); rho, cp, kappa) ≈ HEAT_MEAN .+ cos.(pi .* xc) .* ((1 + z/2)/(1 - z/2))^9/(1 - z) rtol=1e-10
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
    model = Physics(flow=Incompressible(), material=Newtonian(nu=1e-3), turbulence=KOmega(), domain=m)
    zg = patch_bcs(SW, Zerogradient)
    boundaries = (U=[Zerogradient(:left), Zerogradient(:right), DirichletFunction(:bottom, sw_wall), Dirichlet(:top, [0.0, 0.0, 0.0])],
        p=zg, k=zg, omega=zg, nut=zg)
    config = Configuration(; algorithm=PISO(pref=0.0), boundaries,
        solvers=(U=cn_tight(Bicgstab()), p=cn_tight(Cg()), k=cn_tight(Bicgstab()), omega=cn_tight(Bicgstab())),
        schemes=(U=Schemes(), p=Schemes(), k=Schemes(), omega=Schemes()),
        initial=(U=x -> sw_u0(x...), p=0.0, k=x -> sw_k0(x...), omega=x -> sw_w0(x...)))
    model, config, (time=Transient(scheme; dt=Steps(dt), iterations=n), output=nothing)
end

shear_wave(tb, dt, scheme) = (sim = run!(bound(sw_case(tb, dt, scheme))); # from nut = 0
    map(f -> host_cells(tb, sim.region.domain, sim[f]), (:U, :k, :omega)))

# the midpoint form loses some order across the abrupt step changes of Steps(dt) (ratios 2, 1.5, ...)
@testset "$scheme PISO: k-omega, variable steps, moving wall" for (scheme, order) ∈
        on_device(((CrankNicolson(), 1.8), (BDF2(), 1.9), (TRBDF2(), 1.9)), 1)
    r1 = on_backend(tb -> shear_wave(tb, 0.05, scheme); rtol=1e-6)
    if TB.name === :cpu
        r = (r1, shear_wave(TB, 0.025, scheme), shear_wave(TB, 0.0125, scheme))
        @test all(k -> self_order((x[k] for x ∈ r)...) > order, 1:3)
        # a second run! continues the prediction with the step history of the first (k-omega lag copies included)
        full = run!(bound(sw_case(TB, 0.05, scheme; n=8)))
        sim = bound(sw_case(TB, 0.05, scheme; n=8))
        start_run!(sim); foreach(_ -> step!(sim), 1:4); finish!(sim)
        @test run!(sim).clock.history == XCALibre.TimeIntegration.history_levels(scheme)
        @test sim[:U].x.values == full[:U].x.values && sim[:k].values == full[:k].values
        @test rebind!(sim, sim.region.domain).clock.history == 0
    end
end

# advected Taylor-Green vortex in a periodic box: convection and pressure coupling (the face flux predicted to
# tⁿ⁺¹ and add_old_flux!), constant and varying steps; both end at t = 0.24
const TG = test_mesh_2d(24, 24)
function tgv(tb, algorithm, dt, scheme, steps, outer_loops=1)
    pairs = [(:left, :right), (:bottom, :top)]
    m = backend_mesh(tb, TG; periodic_patches=pairs)
    pp = [Periodic(a, b) for (a, b) ∈ pairs]
    model = Physics(flow=Incompressible(), material=Newtonian(nu=0.01), domain=m)
    config = Configuration(; algorithm, solvers=(U=cn_tight(Bicgstab()), p=cn_tight(Cg())),
        schemes=(U=Schemes(), p=Schemes()), boundaries=(U=pp, p=pp),
        initial=(U=x -> SVector(1 - cos(2pi*x[1])*sin(2pi*x[2]), 0.5 + sin(2pi*x[1])*cos(2pi*x[2]), 0.0), p=0.0))
    sim = run!(Simulation(model, config; time=Transient(scheme; dt=steps ? Steps(dt) : dt, iterations=round(Int, 0.24/dt), outer_loops),
        output=nothing))
    host_cells(tb, m, sim[:U]), host_cells(tb, m, sim[:p])
end

# the coefficients the momentum equation lags gain an order per pass
const TG_PISO, TG_COUPLED = PISO(pref=0.0), Coupled(pref=0.0, rtol=1e-10, itmax=100)
@testset "$scheme $(nameof(typeof(algorithm))): advected Taylor-Green vortex, $(steps ? "varying" : "constant") steps, order $order" for
        (algorithm, scheme, steps, order) ∈ on_device(((TG_PISO, CrankNicolson(), true, 2), (TG_PISO, GeneralizedAlpha(0.5), false, 2),
            (TG_PISO, BDF2(), false, 2), (TG_PISO, BDF2(), true, 2), (TG_PISO, TRBDF2(), true, 2), (TG_PISO, ESDIRK3(), false, 3),
            (TG_COUPLED, TRBDF2(), true, 2)), (4, 5))
    r1 = on_backend(tb -> tgv(tb, algorithm, 0.04, scheme, steps, order - 1); rtol=1e-6)
    if TB.name === :cpu
        # levels Δt/2, Δt/4, Δt/8: the pair (Δt, Δt/2) is pre-asymptotic for BDF2 U at constant steps (1.89, then 1.94)
        r = [tgv(TB, algorithm, dt, scheme, steps, order - 1) for dt ∈ (0.02, 0.01, 0.005)]
        for k ∈ 1:2 # U, p
            @test self_order((x[k] for x ∈ r)...) > order - 0.1
        end
    end
end

# PISO, impulsively started lid-driven cavity on a parallelogram mesh (skew 45°): bounded, and after the cold start the
# pressure does not alternate from step to step (‖pⁿ⁺¹ - 2pⁿ + pⁿ⁻¹‖ against ‖pⁿ⁺¹ - pⁿ⁻¹‖)
const CAVITY = test_mesh_2d(20, 20; skew=1.0)
function cavity(tb, scheme; n=100)
    m = backend_mesh(tb, CAVITY)
    model = Physics(flow=Incompressible(), material=Newtonian(nu=1e-3), domain=m)
    walls = (:left, :right, :bottom)
    boundaries = (U=[(Wall(w, [0.0, 0, 0]) for w ∈ walls)..., Dirichlet(:top, [1.0, 0, 0])], p=[Wall(w) for w ∈ (walls..., :top)])
    config = Configuration(; algorithm=PISO(pref=0.0), solvers=(U=cn_tight(Bicgstab()), p=cn_tight(Cg())),
        schemes=(U=Schemes(divergence=LUST()), p=Schemes()), boundaries, initial=(U=[0.0, 0, 0], p=0.0))
    sim = start_run!(Simulation(model, config; time=Transient(scheme; dt=0.01, iterations=n), output=nothing))
    p = [begin step!(sim); host_cells(tb, m, sim[:p]) end for _ ∈ 1:n]
    finish!(sim)
    alternation = maximum(norm(p[i+1] - 2p[i] + p[i-1])/norm(p[i+1] - p[i-1]) for i ∈ 10:n-1)
    host_cells(tb, m, sim[:U]), p[end], [alternation]
end

@testset "PISO $scheme: skewed impulsive cavity, bounded, no alternating pressure" for scheme ∈
        on_device((BDF2(), CrankNicolson(), GeneralizedAlpha(0.5), TRBDF2()), ())
    U, p, alternation = on_backend(tb -> cavity(tb, scheme); rtol=1e-6)
    @test maximum(u -> abs(u[1]), U) < 0.7 && maximum(abs, p) < 1.0 && only(alternation) < 2
end

TB.name === :cpu && @testset "old levels: made when asked, one per field" begin
    elimination(sim) = only(m for (k, m) ∈ sim.region.cache if k isa Tuple && k[1] === :elimination && k[2] === sim[:U])
    steady = bound(incompressible(TB; iterations=1))
    @test isempty(steady.levels.carried) && isempty(steady.region.history.old) && isnothing(elimination(steady).old_flux)
    @test isempty(bound(compressible(TB; iterations=1, transient=false)).region.history.old) # energy rates
    model, config, kw = incompressible(TB; iterations=1, transient=true)
    euler = Simulation(model, config; kw...) # the face memory asks for old(U) and old(phif), nothing is predicted
    @test length(euler.levels.carried) == 2 && all(q -> isnothing(q.start), euler.levels.carried)
    cn = bound(sw_case(TB, 0.05, CrankNicolson(); n=1))
    m0 = elimination(cn).old_flux.m0
    @test only(first(only(q.levels for q ∈ cn.levels.carried if first(q.values) === cn[:phif].values))) === only(m0).values
    # BDF2: the Time term of k reads two levels, shifted with k (a predicted field) in its one pass
    bdf = bound(sw_case(TB, 0.05, BDF2(); n=1))
    k, old = bdf[:k], XCALibre.Simulate.old
    @test solved(bdf, :k).levels.old === (old(bdf.region, k), old(bdf.region, k, 2))
    @test all(map(===, only(only(q.levels for q ∈ bdf.levels.carried if first(q.values) === k.values)),
        (old(bdf.region, k).values, old(bdf.region, k, 2).values)))
end

# a sound wave of finite amplitude on a stream in a periodic gas: godunov! solved implicitly at Courant numbers 2 to 0.5, each
# pass a linearised solve whose Jacobian leaves out the second-order part of the reconstruction, and k-omega
const SOUND = test_mesh_2d(40, 1; lengths=(1.0, 0.025))
function sound_wave(tb, dt, scheme, outer_loops)
    mesh, gamma = backend_mesh(tb, SOUND; periodic_patches=[(:left, :right), (:bottom, :top)]), 1.4
    model = Physics(flow=Compressible(), energy=TotalEnergy(), turbulence=KOmega(), domain=mesh,
        material=IdealGas(cp=gamma/(gamma - 1), gamma=gamma, nu=1e-3, kappa=PrandtlNumber(0.7))) # ρ = a = 1 at rest
    s(x) = 1 + 0.05*sinpi(2x[1])
    config = Configuration(; algorithm=Godunov(flux=HLLC(), reconstruction=LinearUpwind()),
        solvers=NamedTuple{(:W, :k, :omega)}(ntuple(_ -> cn_tight(Bicgstab()), 3)),
        schemes=NamedTuple{(:U, :p, :T, :k, :omega)}(ntuple(_ -> Schemes(), 5)),
        boundaries=NamedTuple{(:U, :p, :T, :k, :omega, :nut)}(ntuple(_ -> [Periodic(:left, :right), Periodic(:bottom, :top)], 6)),
        initial=(U=x -> SVector(s(x) - 0.7, 0.0, 0.0), p=x -> s(x)^gamma/gamma, T=x -> s(x)^(gamma - 1)/gamma,
            k=x -> 1e-2*(1 + 0.5cospi(2x[1])), omega=x -> 5.0*(1 + 0.3sinpi(2x[1])), nut=2e-3))
    sim = run!(Simulation(model, config; time=Transient(scheme; dt, iterations=round(Int, 0.4/dt), outer_loops), output=nothing))
    map(f -> host_cells(tb, mesh, f), (sim.region.fields.rho, sim[:U].x, sim[:p], sim[:k], sim[:omega]))
end
@testset "$scheme godunov!: sound wave, outer_loops = $n, order $order" for (scheme, n, order) ∈
        on_device(((TRBDF2(), 2, 2), (ESDIRK3(), 3, 3)), 1)
    r1 = on_backend(tb -> sound_wave(tb, 0.05, scheme, n); rtol=1e-6)
    if TB.name === :cpu
        r = (r1, sound_wave(TB, 0.025, scheme, n), sound_wave(TB, 0.0125, scheme, n))
        for k ∈ 1:5
            @test self_order((x[k] for x ∈ r)...) > order - 0.2
        end
    end
end

# the user sources of a density-based solver, by conserved quantity, in a uniform gas: a drag -cρU and a heating q; on four cells, of which a second rank has none
struct Drag <: AbstractSource
    c::Float64
end
@maths XCALibre.source((; c)::Drag) = (0.0, -c)
function dragged(tb, scheme)
    mesh, gamma = backend_mesh(tb, test_mesh_2d(4, 1); periodic_patches=[(:left, :right), (:bottom, :top)]), 1.4
    model = Physics(flow=Compressible(), energy=TotalEnergy(), domain=mesh,
        material=IdealGas(cp=gamma/(gamma - 1), gamma=gamma, nu=0.0, kappa=PrandtlNumber(0.7)), sources=(rhoU=(Drag(2.0),), rhoE=((x, t) -> 3.0,)))
    config = Configuration(; algorithm=Godunov(flux=HLLC()), solvers=scheme isa RK2 ? (;) : (W=cn_tight(Bicgstab()),),
        schemes=NamedTuple{(:U, :p, :T)}(ntuple(_ -> Schemes(), 3)),
        boundaries=NamedTuple{(:U, :p, :T)}(ntuple(_ -> [Periodic(:left, :right), Periodic(:bottom, :top)], 3)),
        initial=(U=[0.4, 0.3, 0.0], p=1/gamma, T=1/gamma))
    sim = run!(Simulation(model, config; time=Transient(scheme; dt=0.01, iterations=1), output=nothing))
    map(f -> host_cells(tb, mesh, f), (sim[:rhoU].x, sim[:rhoU].y, sim[:rhoE]))
end
@testset "godunov! user sources, $(nameof(typeof(scheme)))" for (scheme, decay) ∈
        ((RK2(), 1 - 0.02 + 0.02^2/2), (Euler(), 1/1.02))
    rhoU, rhoV, rhoE = on_backend(tb -> dragged(tb, scheme); rtol=1e-12)
    @test all(≈(0.4decay; rtol=1e-9), rhoU) && all(≈(0.3decay; rtol=1e-9), rhoV)
    @test all(≈((1/1.4)/0.4 + 0.125 + 0.03; rtol=1e-9), rhoE)
end

# NEW SECTION: the error of a step
# the second-order solution against the companion of third: C Δt³, and 3/4 of it against two steps of Δt/2
TB.name === :cpu && @testset "TRBDF2: the estimated error against step doubling, order 3" begin
    errors = map((0.01, 0.005)) do dt
        sim = start_run!(heat_sim(TB, Adaptive(initial=dt, tolerance=1.0, max_grow=1.0), TRBDF2(); iterations=100, initial=x -> 1 + cos(pi*x[1])))
        step!(sim); step!(sim) # the first step of a run has no estimate
        s = snapshot(sim)
        step!(sim)
        T = copy(sim[:T].values)
        estimate = sim.algorithm.dt_control.error.error
        restore!(sim, s)
        step!(sim; dt=dt/2); step!(sim; dt=dt/2)
        @test estimate ≈ 4/3*norm(T - sim[:T].values)/norm(T) rtol=0.02
        finish!(sim)
        estimate
    end
    @test log2(errors[1]/errors[2]) ≈ 3 atol=0.2
end

# the left end heats up within 0.002 at t = 0.03: steps are rejected there and none leaves a trace, as the accepted steps
# taken alone give the same end; tolerance 1e-3 of ‖T‖
pulse(x, t, i) = 2 + 3*tanh((t - 0.03)/0.002)
heated() = [DirichletFunction(:left, pulse), Zerogradient(:right), Zerogradient(:bottom), Zerogradient(:top)]
@testset "adaptive steps by the estimated error: rejected steps leave no trace" begin
    adaptive_heat(tb) = heat_sim(tb, Adaptive(initial=1e-3, tolerance=1e-3), TRBDF2(); iterations=40, boundaries=heated())
    T, dts = on_backend(; rtol=1e-8) do tb
        sim, times = start_run!(adaptive_heat(tb)), [0.0]
        while sim.status === :running; step!(sim); push!(times, sim.clock.time); end
        finish!(sim)
        @test sim.algorithm.dt_control.error.rejected > 0
        host_cells(tb, sim.region.domain, sim[:T]), diff(times)
    end
    @test minimum(dts[10:end]) < maximum(dts)/5
    if TB.name === :cpu
        sim = start_run!(adaptive_heat(TB))
        foreach(dt -> step!(sim; dt), dts)
        @test finish!(sim)[:T].values ≈ T rtol=1e-9
        sim = start_run!(adaptive_heat(TB))
        while iszero(sim.algorithm.dt_control.error.rejected); step!(sim); end
        s = snapshot(sim) # right after a rejected step
        T1, T2 = map(1:2) do _
            restore!(sim, s)
            for _ ∈ 1:10; step!(sim); end
            copy(sim[:T].values)
        end
        @test T1 == T2
        finish!(sim)
        @test_throws "estimates the error" heat_sim(TB, Adaptive(initial=1e-3, tolerance=1e-3), BDF2(); iterations=1)
    end
end

const STORE = test_mesh_2d(4, 1)
# the store predicts a field φ(t) given at t⁰, t¹ (Δt = 1) to t² (Δt = r) under its check; the levels φ⁰, φ¹ and φ² = φ(1 + r)
const TI = XCALibre.TimeIntegration
function carried(f, range=nothing; history=TI.TimeHistory())
    TI.extrapolated!(history, f, range)
    only(TI.TimeLevels(history, BDF2()).carried)
end
function predicted_level(f, range, φ; r=0.5)
    q = carried(f, range)
    f.values .= φ(0); TI.shift!(q, 1.0, 1.0, true)
    f.values .= φ(1); TI.shift!(q, r, 1.0, false)
    Array(f.values), Array(only(only(q.levels))), φ(1 + r)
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
    k = ScalarField(STORE)
    q = carried(k)
    k.values .= 1.0; TI.shift!(q, 1.0, 1.0, true)
    k.values .= 0.3; TI.advance!(q, 0.5) # 1 + (0.3 - 1)/0.5 < 0
    @test all(==(0.3), k.values)
    k.values .= 0.8; TI.advance!(q, 0.5)
    @test all(≈(0.6), k.values)
end

# NEW SECTION: explicit integration of an equation
# transport with an inlet value that varies in time, solved alone in a run by an explicit integrator, no solver settings
struct Transported{I} <: XCALibre.ModelFramework.AbstractModel
    integrator::I
end
XCALibre.ModelFramework.fields(::Transported) = (phi=FieldSpec(ScalarField),)
@maths XCALibre.ModelFramework.update!((; phi, integrator, normal, area)::Transported) =
    advance!(Time(phi) + Divergence(($(SVector(1.0, 0.0, 0.0)) ⋅ normal)*area, phi) - Laplacian(0.01, phi) == 0; integrator)

function transported(tb, integrator, dt; scheme=Euler(), tend=0.2)
    m = backend_mesh(tb, HEAT)
    config = Configuration(solvers=(;), schemes=(phi=Schemes(divergence=Linear()),), initial=(phi=x -> sin(3x[1]),),
        boundaries=(phi=[DirichletFunction(:left, (x, t, i) -> sin(8t)), Zerogradient(:right), Zerogradient(:bottom), Zerogradient(:top)],))
    sim = run!(Simulation(Physics(domain=m, models=(Transported(integrator),)), config;
        time=Transient(scheme; dt, iterations=round(Int, tend/dt)), output=nothing))
    TB.name === :cpu && @test length(sim.log.phi.initial_residual) == round(Int, tend/dt) && all(isfinite, sim.log.phi.initial_residual)
    host_cells(tb, m, sim[:phi])
end

@testset "explicit $integrator: order $order, stages at their times, whatever the time scheme of the run" for (integrator, order) ∈
        on_device(((FEuler(), 1), (RK2(), 2), (SSPRK3(), 3)), 3)
    T1 = on_backend(tb -> transported(tb, integrator, 0.02); rtol=1e-10)
    if TB.name === :cpu
        exact = transported(TB, SSPRK3(), 0.00125)
        error(φ) = maximum(abs, φ - exact)
        @test log2(error(T1)/error(transported(TB, integrator, 0.01))) ≈ order atol=0.25
        # a midpoint scheme neither predicts nor advances the unknown, and its clock stands at tⁿ⁺ᵅᶠ
        @test transported(TB, integrator, 0.02; scheme=CrankNicolson()) ≈ T1 rtol=1e-13
    end
end

# ρⁿ⁺¹ from continuity: a uniform φ is a solution of the step, and of every stage when ρ is linear over it
@testset "explicit stages under a varying density: uniform φ kept ($integrator, $(nameof(K)))" for (integrator, K) ∈
        on_device(((FEuler(), ScalarField), (RK2(), VectorField), (SSPRK3(), ScalarField), (SSPRK3(), VectorField), (RK3(), ScalarField),
        (RK5(), ScalarField)), ())
    m = test_mesh_2d(6, 5; jitter=0.15)
    flux, φ, ρ0 = FaceScalarField(m), K(m), ScalarField(m)
    value = K === ScalarField ? 2.5 : SVector(2.5, -1.0, 0.0)
    initialise!(m, φ, (x, y, z) -> value)
    flux.values .= 0.02 .* sin.(1:length(flux)); ρ0.values .= 1 .+ 0.3 .* cos.(1:length(ρ0))
    ρ, clock = zero(ρ0), Clock(Float64; dt=0.1)
    surface_sum!((f, s, i, j) -> -s*flux[f], ρ, m)
    ρ.values .= ρ0.values .+ clock.dt .* ρ.values ./ m.cell_volume
    eqn = Equation(Time(ρ, φ) + Divergence(flux, φ) == 0; name=:φ, mesh=m, bcs=bind_patches((φ=patch_bcs(m, Zerogradient),), m).φ,
        schemes=Schemes(divergence=Upwind()), time=Euler(), rho_old=ρ0, clock, integrator)
    times = Float64[]
    advance!(() -> push!(times, clock.time), eqn)
    @test all(i -> isapprox(φ[i], value; rtol=1e-14), 1:length(φ))
    @test times ≈ Float64[s.from*clock.dt - clock.dt for s ∈ stages(integrator)[2:end]] && clock.time == 0 # the clock stands at the end of the step
end

# a flux of a user on two fields advanced as one unknown, against the framework's scalar equations: upwind transport of each
struct CarriedPair{Q,S} <: StateFlux
    flux::Q
    W::S
end
XCALibre.Adapt.@adapt_structure CarriedPair
XCALibre.conditions(::CarriedPair) = (:a, :b)
XCALibre.state_flux((; flux, W)::CarriedPair, face, scheme) = (q = flux[face.id]; map(x -> q*x, ifelse(q >= 0, W[face.P], W[face.N])))
XCALibre.state_flux((; flux, W)::CarriedPair, face, c, laws) =
    map((bc, r, φ) -> flux[face.index]*face_value(bc, r, φ[face.cell], face), values(c), values(laws), values(W.fields))

TB.name === :cpu && @testset "two fields with a flux of a user advance as their scalar equations" begin
    m = test_mesh_2d(6, 5; jitter=0.15)
    flux, clock = FaceScalarField(m), Clock(Float64; dt=0.1)
    flux.values .= 0.02 .* sin.(1:length(flux))
    a, b = ScalarField(m), ScalarField(m)
    initialise!(m, a, (x, y, z) -> 1 + x*y); initialise!(m, b, (x, y, z) -> cos(3x))
    W = copyto!(StateField((; a=zero(a), b=zero(b))), StateField((; a, b)))
    bcs = bind_patches((a=patch_bcs(m, Zerogradient), b=[Dirichlet(:left, 2.0), Neumann(:right, 0.3), Dirichlet(:top, 1.0), Zerogradient(:bottom)]), m)
    kw = (; mesh=m, time=Euler(), clock, integrator=RK2())
    carried(sources=0; more...) = Equation(Time(W) + Divergence(CarriedPair(flux, W), W) == sources; name=:W, bcs, schemes=nothing, kw..., more...)
    pair = carried(Source((; b=2.0)))
    scalars = map((φ, name, S) -> Equation(Time(φ) + Divergence(flux, φ) == Source(S); name, bcs=bcs[name], schemes=Schemes(divergence=Upwind()), kw...), (a, b), (:a, :b), (0.0, 2.0))
    stats = advance!(pair)
    @test occursin("state of a, b", sprint(show, MIME"text/plain"(), pair))
    @test_throws "given by quantity" carried(Source(1.0))
    @test_throws "by quantity" carried(; bounds=(0, 1))
    @test_throws "advance!" solve!(pair)
    @test all(map((r, e) -> r.initial_residual ≈ advance!(e).initial_residual, stats, scalars))
    @test W.fields.a.values ≈ a.values rtol=1e-14
    @test W.fields.b.values ≈ b.values rtol=1e-14
end

# NEW SECTION: godunov! local time stepping (cell time steps in the explicit stages)
godunov_lts(tb) = (sim = run!(bound(godunov(tb; iterations=10, dt=nothing, pseudo_time=lts()))); host_cells(tb, sim.region.domain, sim[:rho]))

@testset "godunov! local time stepping" begin
    rho = on_backend(godunov_lts; rtol=1e-8)
    @test all(isfinite, rho) && all(>(0), rho)
end

# the MUSCL face states read gradients limited as their fields: p, and ρ (no schemes of its own), with the limiter of p
@testset "godunov! reconstruction gradients take the limiter of p" begin
    sim = bound(godunov(TB; iterations=1, plimiter=MFaceBased()))
    @test all(n -> all(g -> g.limiter isa MFaceBased, [g for g ∈ values(sim.region.cache) if g isa Grad && g.field === sim[n]]), (:p, :rho))
end

# the diffusive rate reads ν + ν_t of the current cells, the initial ones at the first time step
@testset "godunov! diffusive time step reads ν + ν_t" begin
    sim = bound(godunov(TB; iterations=1, turbulence=KOmegaSST()))
    Γ = only(sim.algorithm.dt_control.courant.criteria).diffusivity
    @test sim[:nut] ∈ Γ.fields
end

# NEW SECTION: cpiso! midpoint schemes and BDF2
# acoustic wave (Mach 10⁻³) at rest (2 passes) or in a Mach 0.3 flow (4: the convection of the predictor lags a pass); scaled fields
const AC = test_mesh_2d(32, 2; lengths=(1.0, 2/32))
const AC_C = sqrt(1.4*287.0*300.0)
ac_p0(x, y, z) = 101325.0*(1 + 1.4e-3cos(2pi*x))
const AC_DT, AC_TEND = 4.4e-5, 32*4.4e-5

function acoustic(tb, dt, scheme, outer_loops, energy=SensibleEnthalpy; mach=0.0)
    m = backend_mesh(tb, AC; periodic_patches=[(:left, :right), (:bottom, :top)])
    pp = [Periodic(:left, :right), Periodic(:bottom, :top)]
    model = Physics(flow=Compressible(), material=IdealGas(nu=1e-3, cp=1005.0, gamma=1.4),
        energy=energy(Tref=0.0), domain=m)
    config = Configuration(solvers=(U=cn_tight(Bicgstab()), p=cn_tight(Bicgstab()), T=cn_tight(Bicgstab())),
        schemes=(U=Schemes(), p=Schemes(), T=Schemes()), boundaries=(U=pp, p=pp, T=pp),
        initial=(U=[mach*AC_C, 0.0, 0.0], p=x -> ac_p0(x...), T=300.0))
    sim = run!(Simulation(model, config; time=Transient(scheme; dt, iterations=round(Int, AC_TEND/dt), outer_loops), output=nothing))
    ρ0 = 101325.0/(287.0*300.0)
    [SVector((u - mach*AC_C)/0.35, (p - 101325.0)/141.9, (r - ρ0)/(1e-3ρ0), (T - 300.0)/0.12) for (u, p, r, T) ∈
        zip(gather_cells(tb, m, sim[:U].x.values), (gather_cells(tb, m, sim[f].values) for f ∈ (:p, :rho, :T))...)]
end

@testset "$scheme cpiso! $energy: acoustic wave at Mach $mach, outer_loops = $outer" for (scheme, energy, mach, outer) ∈
        on_device([[(s, e, M, M > 0 ? 4 : 2) for s ∈ (CrankNicolson(), GeneralizedAlpha(0.5), BDF2())
            for e ∈ (SensibleEnthalpy, InternalEnergy) for M ∈ (0.0, 0.3)]; (TRBDF2(), SensibleEnthalpy, 0.3, 4)], (1, 6))
    r1 = on_backend(tb -> acoustic(tb, AC_DT, scheme, outer, energy; mach); rtol=1e-8)
    if TB.name === :cpu
        r2, r4 = (acoustic(TB, AC_DT/k, scheme, outer, energy; mach) for k ∈ (2, 4))
        for k ∈ 1:4 # U, p, ρ, T
            @test self_order((map(x -> x[k], r) for r ∈ (r1, r2, r4))...) > 1.9
        end
    end
end

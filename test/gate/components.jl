# Components: models without a mesh joined to patches by the ports of an interface. A lumped body on a slab gives the
# analytic temperatures and conserves energy; restart, restore! and a retried step; files, log, limits and errors. On cuda
# and mpi one row per kernel family.
include(joinpath(@__DIR__, "common.jl"))
import XCALibre.Driver as DR
import XCALibre.ModelFramework as MF
using XCALibre.ModelFramework: set!
import XCALibre.Simulate as SI
import XCALibre.Distribute as D

on(m) = backend_mesh(TB, m)
barrier() = is_distributed(TB) && D.MPI.Barrier(TB.comm)
root() = !is_distributed(TB) || D.MPI.Comm_rank(TB.comm) == 0
errmsg(f) = try (f(); "") catch e sprint(showerror, e) end
cells(sim, at, n=:T) = host_cells(TB, SI.mesh(DR.find_run(sim, at).region), sim[at => n])

# a body of one temperature with heat capacity C (J/K), heated by P (W) and losing G (W/K) to 300 K, on a contact of conductance h
@kwdef struct Body <: AbstractComponent
    C::Float64 = 0.0
    G::Float64 = 0.0
    P::Float64 = 0.0
    h::Float64 = 50.0
    dt_max::Float64 = Inf
    into::Float64 = 1.0 # -1 where the interface names the port first: its flux is then out of the body
end
MF.ports(::Body) = :skin
MF.fields(::Body) = (T=ScalarSpec(300.0),)
MF.max_dt(m::MF.Bound{Body}) = m.params.dt_max
@maths function MF.update!((; T, C, G, P, h, into, skin, Δt)::Body)
    per_dt = iszero(C) ? 0.0 : C/Δt
    T .= (per_dt*old(T) + G*300.0 + P + into*skin.Q)/(per_dt + G)
    set!(skin; T, h)
end

cell_volumes(sim) = gather_cells(TB, SI.mesh(first(sim.regions)), SI.mesh(first(sim.regions)).cells.volume)

on_body(; body, slab=slab_regions(; on_backend=on), sides=(:a => :right, :body => :skin), iterations, dt=nothing, scheme=Euler(), passes=40, rtol=1e-10,
        relax=1, directory=shared_dir(TB), output=nothing, kw...) =
    Simulation(; regions=(; slab.a), components=(; body), interfaces=(contact=Interface(sides...; law=ConjugateHeat(), map=Averaged(), rtol, relax),),
        coupling=Partitioned(passes=passes), directory, output, time=run_time(; dt, iterations, scheme), kw...)

@testset "a slab on a lumped body: the analytic temperatures, port $(i == 1 ? "second" : "first"), relax = $relax" for
        (i, relax) ∈ on_device([(1, 1.0), (2, 0.7)], [2])
    sides = (:a => :right, :body => :skin)
    sim = run!(on_body(; body=Body(G=10.0, P=5.0, into=i == 1 ? 1 : -1), slab=slab_regions(; on_backend=on), sides=i == 1 ? sides : reverse(sides), relax, iterations=60))
    # through the area 0.1: 400 K, 0.5 m of conductivity 1, the contact, and the body at 300 + (Q + P)/G
    Q = (400 - 300 - 5.0/10)/(0.5/0.1 + 1/(50*0.1) + 1/10)
    @test sim.status === :converged
    @test sim[:body => :T][] ≈ 300 + (Q + 5)/10 rtol=1e-9
    @test minimum(cells(sim, :a)) ≈ 400 - Q/0.1*0.45 rtol=1e-9
    @test last(only(sim.interfaces).fluxes.Q) ≈ (i == 1 ? Q : -Q) rtol=1e-8
    @test sim.log.contact.imbalance[end] <= 1e-10 && sim.log.body.T.initial_residual[end] <= 1e-6
    @test sim.log.T === sim.log.a.T # the only region needs no name
end

@testset "a slab and a body exchange heat: energy is conserved; restore!, restart and files" begin
    straight, split = shared_dir(TB), shared_dir(TB)
    (; a) = slab_regions(; on_backend=on)
    slab = (; a=(first(a), Configuration(; last(a).schemes, last(a).solvers, last(a).initial, boundaries=(T=Zerogradient.([:left, :bottom, :top]),))))
    case(dir; iterations=6, kw...) = on_body(; body=Body(C=2.0, P=5.0), slab, iterations, dt=1e-2, passes=30, rtol=1e-11,
        output=Output(every=Iterations(6)), directory=dir, checkpoint=Checkpoint(every=Iterations(3)), overwrite=true, kw...)
    values(sim) = (cells(sim, :a), sim[:body => :T][], only(sim.components).model.cache[:change].T, sim.log.body.T.initial_residual, sim.log.contact.imbalance)
    sim = run!(case(straight))
    volume = cell_volumes(sim)
    @test sum(volume.*(cells(sim, :a) .- 350)) + 2*(sim[:body => :T][] - 300) ≈ 5*0.06 rtol=1e-8
    @test 300 < sim[:body => :T][] < 350 && all(<=(6), sim.log.body.T.step)
    one = start_run!(case(split))
    foreach(_ -> step!(one), 1:3)
    s, at3 = snapshot(one), deepcopy(values(one))
    foreach(_ -> step!(one), 1:2)
    at5 = deepcopy(values(one))
    @test (restore!(one, s); isequal(values(one), at3))
    @test (foreach(_ -> step!(one), 1:2); isequal(values(one), at5))
    restore!(one, s)
    finish!(one)
    two = run!(case(split; restart=LatestCheckpoint(), overwrite=false))
    @test isequal(values(two), values(sim))
    described = sprint(show, MIME("text/plain"), describe(sim)) # every rank
    barrier()
    root() || return
    lines = readlines(joinpath(straight, "postProcessing", "body", "values.csv"))
    @test read(joinpath(split, "postProcessing", "body", "values.csv"), String) == join(lines .* "\n") && length(lines) == 7
    @test startswith(lines[1], "time [s],T,residual_T")
    @test occursin("body Body, ports :skin", described) && occursin("Body", read(joinpath(straight, "case.json"), String))
end

is_distributed(TB) && @testset "a case with a component restarts on one rank from the checkpoint of several" begin
    dir = shared_dir(TB)
    case(tb; kw...) = on_body(; body=Body(C=2.0, P=5.0), slab=slab_regions(; on_backend=m -> backend_mesh(tb, m)), dt=1e-2, passes=1, kw...)
    run!(case(TB; iterations=3, directory=dir, checkpoint=Checkpoint(every=Iterations(3))))
    root() || return
    again = run!(case(SERIAL; iterations=6, directory=mktempdir(), restart=joinpath(dir, "checkpoints", "3")))
    straight = run!(case(SERIAL; iterations=6, directory=mktempdir()))
    @test again[:body => :T][] ≈ straight[:body => :T][] rtol=1e-9
    @test Array(again[:a => :T].values) ≈ Array(straight[:a => :T].values) rtol=1e-9
end

# ports that set a profile over the patch, and a component that faces patches itself
struct Profile <: AbstractComponent end
MF.ports(::Profile) = (:skin,)
MF.start!(m::MF.Bound{Profile}) = set!(m.skin; T=x -> 300 + 100x[2], h=1e3)
MF.update!(::MF.Bound{Profile}) = nothing
@testset "a port sets a function of the position; it reads averages" begin
    sim = run!(on_body(; body=Profile(), slab=slab_regions(; on_backend=on), iterations=60))
    s = first(only(sim.interfaces).sides)
    T, y = Array(XCALibre.Discretise.patch_data(only(s.coupled).condition).other.T), [x[2] for x ∈ Array(SI.PatchView(SI.mesh(s.bound), s.faces).centres)]
    @test T ≈ 300 .+ 100y
    near = BoundaryCell(sim[:a => :T], SI.mesh(s.bound))
    @test sim.components[1].model.skin.T ≈ surface_average(sim.regions.a, near, :right) rtol=1e-9
end

struct Heater <: AbstractComponent
    q::Float64 # W/m² at the first patch, twice that at the second
end
MF.ports(::Heater) = (:a => :right, :b => :left)
MF.fields(::Heater) = (q=PatchFieldSpec((:a => :right, :b => :left)), total=ScalarSpec())
function MF.update!(m::MF.Bound{Heater})
    foreach((q, k) -> fill!(q, k*m.params.q), m.q, (1, 2))
    set!(m.total, m.params.q*0.3)
end
struct Heated{P,Q} <: AbstractBoundary
    patch::P
    q::Q
end
Heated(patch) = Heated(patch, on_patch(:q))
@maths XCALibre.boundary_law((; q)::Heated) = DiffusiveFlux(q)
heated(slabs) = (a=with(slabs.a, Heated(:right)), b=with(slabs.b, Heated(:left)))
with((model, c), bc) = (model, Configuration(; c.schemes, c.solvers, c.initial, boundaries=(T=[c.boundaries.T; bc],)))
@testset "a component heats the patches it faces; restore! and restart" begin
    slabs, dir = slab_regions(; kappa=(1.0, 1.0), on_backend=on), shared_dir(TB)
    case(; iterations=5, kw...) = Simulation(; regions=heated(slabs), components=(heater=Heater(20.0),), output=nothing, directory=dir,
        time=Transient(; dt=1e-2, iterations), kw...)
    values(sim) = (cells(sim, :a), cells(sim, :b), sim[:heater => :total][], map(Array, sim[:heater => :q]))
    sim = start_run!(case())
    foreach(_ -> step!(sim), 1:3)
    s = snapshot(sim)
    foreach(_ -> step!(sim), 1:2)
    at5 = deepcopy(values(sim))
    @test at5[3] == 6.0 && all(==(40.0), at5[4][2])
    @test (restore!(sim, s); foreach(_ -> step!(sim), 1:2); isequal(values(sim), at5))
    finish!(sim)
    run!(case(iterations=3, checkpoint=Checkpoint(every=Iterations(3))))
    @test isequal(values(run!(case(restart=LatestCheckpoint()))), at5)
    steady = run!(Simulation(; regions=heated(slab_regions(; kappa=(1.0, 1.0), on_backend=on)), components=(heater=Heater(20.0),), output=nothing,
        directory=dir, time=run_time(iterations=60)))
    @test maximum(cells(steady, :a)) ≈ 400 + 20*0.45
    @test maximum(cells(steady, :b)) ≈ 300 + 40*0.2625
end

TB.name === :cpu && @testset "the step limit of a component and a step taken again" begin
    sim = on_body(; body=Body(C=2.0, dt_max=4e-3), iterations=2, dt=1e-2)
    @test run!(sim).clock.time ≈ 8e-3
    case() = start_run!(on_body(; body=Body(C=0.2, P=20.0), scheme=TRBDF2(), iterations=12, dt=Adaptive(initial=2e-2, tolerance=1e-3)))
    sim, times = case(), [0.0]
    while sim.status === :running; step!(sim); push!(times, sim.clock.time); end
    alone = case()
    foreach(dt -> step!(alone; dt), diff(times))
    @test only(sim.runs).algorithm.dt_control.error.rejected > 0
    foreach(finish!, (sim, alone))
    @test cells(alone, :a) ≈ cells(sim, :a) rtol=1e-8
    @test alone[:body => :T][] ≈ sim[:body => :T][] rtol=1e-8
end

struct Silent <: AbstractComponent end # sets nothing at its port
MF.ports(::Silent) = (:skin,)
MF.update!(::MF.Bound{Silent}) = nothing
struct Meshed <: AbstractComponent end
MF.ports(::Meshed) = (:skin,)
MF.fields(::Meshed) = (T=FieldSpec(ScalarField),)
MF.update!(::MF.Bound{Meshed}) = nothing
TB.name === :cpu && @testset "errors of a case with components name what is wrong" begin
    slabs = slab_regions()
    contact(sides...; map=Averaged(), law=ConjugateHeat()) = (contact=Interface(sides...; law, map),)
    bind(; components=(; body=Body(G=1.0)), interfaces=contact(:a => :right, :body => :skin), regions=(; slabs.a), kw...) =
        errmsg(() -> Simulation(; regions, components, interfaces, output=nothing, directory=mktempdir(), time=Steady(iterations=1), kw...))
    @test bind() == ""
    @test occursin("whose ports are skin", bind(interfaces=contact(:a => :right, :body => :skln)))
    @test occursin("give `map=Averaged()`", bind(interfaces=contact(:a => :right, :body => :skin; map=Conformal())))
    @test occursin("two patches, which Averaged()", bind(regions=slabs, interfaces=contact(:a => :right, :b => :left)))
    @test occursin("two ports", bind(components=(body=Body(), other=Body()), interfaces=contact(:body => :skin, :other => :skin)))
    @test occursin("no interface joins the port skin", bind(interfaces=(;)))
    @test occursin("share one set of names", bind(components=(; a=Body())))
    @test occursin("which takes a law", bind(interfaces=contact(:a => :right, :body => :skin; law=nothing)))
    @test occursin("is an AbstractComponent", bind(components=(; body=1)))
    @test occursin("has no mesh", bind(components=(; body=Meshed())))
    @test occursin("on_patch(:q)", bind(components=(;), interfaces=(;), regions=heated(slabs)))
    @test occursin("of no region", bind(components=(; heater=Heater(1.0)), interfaces=(;)))
    @test occursin("gives no `h` at its port skin", errmsg(() -> run!(on_body(; body=Silent(), slab=slabs, iterations=1))))
    @test occursin("takes h, T, not Q", errmsg(() -> set!(only(only(on_body(; body=Body(G=1.0), slab=slabs, iterations=1).components).ports); Q=1.0)))
    @test occursin("has no value p; it has h, T, Q", errmsg(() -> only(only(on_body(; body=Body(G=1.0), slab=slabs, iterations=1).components).ports).p))
    @test occursin("above 0 and at most 1", errmsg(() -> Interface(:a => :right, :body => :skin; law=ConjugateHeat(), relax=0)))
end

# NEW SECTION: radiation between surfaces and to the surroundings

const SB = 5.670374419e-8
root(f, a, b) = (for _ ∈ 1:80; c = (a + b)/2; f(c) > 0 ? (a = c) : (b = c); end; a) # of a function that falls
TB.name === :cpu && @testset "view factors: a cube, concentric cylinders, faces that see one another in part" begin
    square(c, u, v) = [c - u - v, c + u - v, c + u + v, c - u + v]
    axes3 = [SVector(0.5, 0, 0), SVector(0, 0.5, 0), SVector(0, 0, 0.5)]
    sides = [(s*axes3[k], axes3[mod1(k + 1, 3)], axes3[mod1(k + 2, 3)]) for k ∈ 1:3 for s ∈ (1, -1)]
    cube, inwards = [square(n, u, v) for (n, u, v) ∈ sides], [-2n for (n, _, _) ∈ sides]
    F, area = view_factors(cube, inwards; closed=false)
    @test F[1, 2] ≈ 0.199824896 rtol=1e-3
    @test vec(sum(F; dims=2)) ≈ ones(6) && area ≈ ones(6)
    ring(r, n, s) = (at(t) = SVector(r*cospi(2t/n), r*sinpi(2t/n), 0.0); ([[at(i), at(i + 1)] for i ∈ 1:n], [s*normalize(at(i + 0.5)) for i ∈ 1:n]))
    (inner, n₁), (outer, n₂) = ring(1.0, 24, 1), ring(2.0, 24, -1)
    F, area = view_factors([inner; outer], [n₁; n₂])
    @test sum(F[25:48, 1:24])/24 ≈ 0.5 rtol=1e-10
    @test area.*F ≈ (area.*F)' && all(iszero, F[1:24, 1:24])
    @test occursin("do not close a space", errmsg(() -> view_factors(outer[1:12], n₂[1:12])))
    @test occursin("sees none", errmsg(() -> view_factors([cube; [[0.01x + SVector(2.0, 0, 0) for x ∈ cube[1]]]], [inwards; [-inwards[1]]])))
    # a strip that crosses the plane of another is seen from there on
    ground, wall = [SVector(0.0, 0, 0), SVector(1.0, 0, 0)], [SVector(1.0, -1, 0), SVector(1.0, 1, 0)]
    @test view_factors([ground, wall], [SVector(0, 1, 0), SVector(-1, 0, 0)]; closed=false)[1][1, 2] ≈ (2 - √2)/2
end

@testset "a wall that loses heat by convection and radiation" begin
    (; a) = slab_regions(; on_backend=on)
    wall = ExternalWall(:right; h=5.0, T_inf=300.0, emissivity=0.8, T_rad=280.0)
    region = (first(a), Configuration(; last(a).schemes, last(a).solvers, last(a).initial, boundaries=(T=[filter(bc -> bc.patch !== :right, last(a).boundaries.T); wall],)))
    sim = run!(Simulation(; regions=(; a=region), output=nothing, directory=shared_dir(TB), time=run_time(iterations=30)))
    T = root(T -> (400 - T)/0.5 + 5*(300 - T) + 0.8SB*(280^4 - T^4), 280.0, 400.0)
    @test minimum(cells(sim, :a)) ≈ 400 - (400 - T)*0.9 rtol=1e-9
    @test_throws "is not negative" ExternalWall(:right; h=-5.0, T_inf=300.0)
    @test_throws "needs the temperature of the fluid" ExternalWall(:right; h=5.0)
end

# a square cavity between four solids: a hot one below, the others good conductors held at 300 K
function cavity(; T_hot=1000.0, flow=nothing)
    solid(cells, lengths, origin, kappa, cavity, back, T) = (Physics(; flow, material=ConductingSolid(rho=1.0, cp=1.0, kappa=kappa), energy=Conduction(),
            domain=on(test_mesh_2d(cells...; lengths, origin))),
        Configuration(schemes=(T=Schemes(),), solvers=(T=SolverSetup(; solver=isnothing(flow) ? Cg() : Bicgstab(), rtol=1e-12),),
            boundaries=(T=[ExternalWall(cavity; extra_flux=:q_rad); Dirichlet(back, T); Zerogradient.(setdiff([:left, :right, :bottom, :top], (cavity, back)))],), initial=(; T)))
    (hot=solid((4, 3), (1.0, 0.1), (0.0, -0.1), 5.0, :top, :bottom, T_hot), roof=solid((5, 2), (1.0, 0.1), (0.0, 1.0), 1e6, :bottom, :top, 300.0),
        west=solid((2, 4), (0.1, 1.0), (-0.1, 0.0), 1e6, :right, :left, 300.0), east=solid((2, 3), (0.1, 1.0), (1.0, 0.0), 1e6, :left, :right, 300.0))
end
const CAVITY = SurfaceRadiation(patches=(:hot => :top, :roof => :bottom, :west => :right, :east => :left), emissivity=(0.7, 1.0, 1.0, 1.0))
@testset "radiation in a closed cavity: the exchange of two surfaces, no net heat" begin
    sim = run!(Simulation(; regions=cavity(), components=(; radiation=CAVITY), output=nothing, directory=shared_dir(TB), time=run_time(iterations=60)))
    T = root(T -> 5*(1000 - T)/0.1 - 0.7SB*(T^4 - 300^4), 300.0, 1000.0)
    Q = sim[:radiation => :Q][]
    @test sim.status === :converged
    @test Q[1] ≈ -0.7SB*(T^4 - 300^4) rtol=1e-5
    @test abs(sum(Q)) <= 1e-10*abs(Q[1])
    @test minimum(cells(sim, :hot)) ≈ 1000 - (1000 - T)*5/6 rtol=1e-6
end

TB.name === :cpu && @testset "radiation in a transient of solids that move: the heat of the new temperatures; the contract" begin
    regions = cavity(flow=PrescribedMotion(RigidRotation(0.0, (0, 0, 1))))
    case(radiation; iterations=4, passes=20, kw...) = Simulation(; regions, components=(; radiation), coupling=Partitioned(passes=passes),
        time=Transient(; dt=1e-3, iterations), kw...)
    sim = run!(case(CAVITY; iterations=1, output=nothing, directory=mktempdir()))
    q, T = sim[:radiation => :q_rad][1], cells(sim, :hot)[end]
    surface = root(Ts -> 5*(T - Ts)/(0.1/6) - 0.7SB*(Ts^4 - 300^4), 300.0, 1000.0)
    @test T < 990
    @test q[end][1] ≈ -0.7SB*(surface^4 - 300^4) rtol=1e-4
    test_component(CAVITY, case)
end

@testset "ConjugateHeat with the heat its surface radiates to an environment, on the $(first(side)) side" for side ∈ on_device([:a => :right, :b => :left], [2])
    slabs = slab_regions(; kappa=(1.0, 2.0), on_backend=on)
    case(; law=ConjugateHeat(extra_flux=:q_rad), kw...) = Simulation(; regions=slabs, components=(sky=SurfaceRadiation(patches=side, emissivity=0.9, T_environment=900.0),),
        interfaces=(contact=Interface(:a => :right, :b => :left; law, rtol=1e-8, relax=first(side) === :a ? 1 : 0.8),), output=nothing, directory=shared_dir(TB), time=run_time(iterations=80), kw...)
    sim = run!(case())
    T = root(T -> (400 - T)/0.5 + 2*(300 - T)/0.3 + 0.9SB*(900^4 - T^4), 300.0, 900.0)
    @test sim.status === :converged
    @test maximum(cells(sim, :b)) ≈ 300 + (T - 300)*(0.3 - 0.0375)/0.3 rtol=1e-7
    @test maximum(cells(sim, :a)) ≈ 400 + (T - 400)*0.9 rtol=1e-7
    TB.name === :cpu && @test occursin("extra_flux", errmsg(() -> case(law=ConjugateHeat(extra_flux=:q_ra))))
end

# NEW SECTION: the flow through ports

# what a component gives its ports, constants or functions of what they read
struct Core{F} <: AbstractComponent
    give!::F
    names::Tuple
end
MF.ports(c::Core) = c.names
MF.update!(m::MF.Bound{<:Core}) = m.params.give!(m)

flow_solver(solver, relax) = SolverSetup(; preconditioner=Jacobi(), solver, relax, rtol=1e-4, atol=1e-14)
const AIR = IdealGas(cp=1005.0, gamma=1.4, nu=1e-5, kappa=PrandtlNumber(0.7))
# a straight duct with slip walls; `ends` gives the conditions, by field, of an end no port has
function duct(mesh, ends=(;); U, p=1e5, T=300.0, flow=Compressible(), energy=SensibleEnthalpy(Tref=288.15), material=AIR, turbulence=nothing, initial=(;), algorithm=CSIMPLEC(), sides=(:bottom, :top))
    bcs(n) = [get(ends, n, []); Slip.(sides)...]
    others = isnothing(turbulence) ? () : (:k, :omega, :nut)
    solved = (:U, :p, filter(!=(:nut), others)..., (isnothing(energy) ? () : (:T,))...)
    upwind = Schemes(divergence=Upwind())
    Physics(; flow, material, energy, turbulence, domain=on(mesh)), Configuration(; algorithm,
        schemes=(; (n => n === :p ? Schemes() : upwind for n ∈ solved)...), initial=(; U, p, (isnothing(energy) ? (;) : (; T, rho=p/287.14/T))..., initial...),
        solvers=algorithm isa Godunov ? (;) : (; (n => flow_solver(Bicgstab(), n === :p ? 0.7 : 0.8) for n ∈ solved)...), boundaries=(; (n => bcs(n) for n ∈ (solved..., others...))...))
end
flow_run(; regions, core, interfaces, iterations, dt=nothing, coupling=Partitioned(), directory=shared_dir(TB), kw...) =
    Simulation(; regions, components=(; core), interfaces, coupling, output=nothing, directory, time=run_time(; dt, iterations, tolerance=1e-9), kw...)

const CP, KAPPA = 1005.0, 3.5 # cp/R
@testset "a gas from a reservoir through ports, $(nameof(typeof(algorithm))), $(nameof(typeof(energy))): the isentropic velocity" for
        (flow, energy, algorithm, dt) ∈ on_device([(Compressible(), SensibleEnthalpy(Tref=288.15), CSIMPLEC(), nothing),
                (WeaklyCompressible(), InternalEnergy(Tref=288.15), CPISO(), 1e-3)], [])
    core = Core(m -> (set!(m.outlet; p0=1.1e5, T0=600.0); set!(m.inlet; p=1e5)), (:inlet, :outlet))
    regions = (; duct=duct(test_mesh_2d(8, 2; lengths=(0.4, 0.1)); U=[150.0, 0, 0], T=580.0, flow, energy, algorithm))
    sim = run!(flow_run(; regions, core, iterations=100, dt, interfaces=(intake=Interface(:duct => :right, :core => :inlet; law=FlowPort(), map=Averaged(weight=MassFlux())),
        exhaust=Interface(:core => :outlet, :duct => :left; law=FlowPort(), map=Averaged()))))
    T = 600*(1/1.1)^(1/KAPPA)
    U = sqrt(2CP*(600 - T))
    @test all(u -> isapprox(u, [U, 0, 0]; rtol=1e-5), cells(sim, :duct, :U))
    @test cells(sim, :duct) ≈ fill(T, 16) rtol=1e-6
    (; inlet, outlet) = only(sim.components).model
    @test [inlet.mdot, outlet.mdot] ≈ fill(1e5/(CP/KAPPA*T)*U*0.1, 2) rtol=1e-5
    @test [inlet.T0, inlet.p0] ≈ [600, 1.1e5] rtol=1e-6
    @test inlet.H ≈ inlet.mdot*CP*(600 - 288.15) rtol=1e-6
end

# the same reservoir given by the conditions of the patch
inlet_run(ends; iterations=150, dt=nothing, kw...) = (region = duct(test_mesh_2d(8, 2; lengths=(0.4, 0.1)), ends; kw...);
    run!(Simulation(region...; output=nothing, directory=shared_dir(TB), time=run_time(; dt, iterations, tolerance=1e-10))))
const RESERVOIR = (p=[TotalPressure(:left, 1.1e5), Dirichlet(:right, 1e5)], U=[FlowDirection(:left), Zerogradient(:right)],
    T=[TotalTemperature(:left, 600.0), Zerogradient(:right)])
@testset "a gas from a reservoir by TotalPressure and TotalTemperature, $name" for (name, kw...) ∈ on_device((
        ("CSIMPLEC", :T => 580.0), ("CSIMPLEC, the static temperature given", :T => 580.0, :ends => (; RESERVOIR..., T=[Dirichlet(:left, 600*(1/1.1)^(1/KAPPA)), Zerogradient(:right)])),
        ("CPISO, internal energy, functions of time", :T => 580.0, :flow => WeaklyCompressible(), :energy => InternalEnergy(Tref=288.15), :algorithm => CPISO(), :dt => 1e-3,
            :ends => (; RESERVOIR..., p=[TotalPressure(:left, (x, t, i) -> 1.1e5), Dirichlet(:right, 1e5)], T=[TotalTemperature(:left, (x, t, i) -> 600.0), Zerogradient(:right)])),
        ("Godunov", :T => 580.0, :energy => TotalEnergy(), :algorithm => Godunov(flux=HLLC()), :iterations => 1500)), (1, 4))
    kw = (; ends=RESERVOIR, kw...)
    sim = inlet_run(kw.ends; U=[150.0, 0, 0], Base.structdiff(kw, (; ends=0))...)
    T = 600*(1/1.1)^(1/KAPPA)
    @test all(u -> isapprox(u, [sqrt(2CP*(600 - T)), 0, 0]; rtol=1e-5), cells(sim, :main, :U))
    @test cells(sim, :main, :T) ≈ fill(T, 16) rtol=1e-6
end
TB.name === :cpu && @testset "the mass flow of MassFlowInlet, inclined; the speed of an incompressible flow from its total pressure" begin
    ṁ, d = 3.0, SVector(1.0, 0.2, 0.0)
    sim = inlet_run((U=[MassFlowInlet(:left, ṁ; direction=d), Zerogradient(:right)], p=[Zerogradient(:left), Dirichlet(:right, 1e5)],
        T=[TotalTemperature(:left, 400.0), Zerogradient(:right)]); U=[50.0, 0, 0], sides=(:bottom, :top))
    faces = SI.patch_faces(sim.region, :left)
    host(n) = Array(sim[n].values)
    @test sum(host(:mdotf)[faces]) ≈ -ṁ rtol=1e-6
    @test all(f -> isapprox(sim[:Uf].y.values[f], 0.2*sim[:Uf].x.values[f]; rtol=1e-8), first(faces, 1))
    water = (flow=Incompressible(), energy=nothing, material=Newtonian(nu=1e-5, rho=1000.0), p=0.0)
    sim = inlet_run((U=[FlowDirection(:left), Zerogradient(:right)], p=[TotalPressure(:left, 50.0), Dirichlet(:right, 0.0)]); U=[8.0, 0, 0], algorithm=SIMPLEC(), water...)
    @test all(u -> isapprox(u, [10, 0, 0]; rtol=1e-5), cells(sim, :main, :U))
    # gradients made in one loop are those made alone: the total pressure reads the velocity at the inlet, which is not that of its cells
    sim = inlet_run((U=[FlowDirection(:left, [1.0, 0.2, 0.0]), Zerogradient(:right)], p=[TotalPressure(:left, 50.0), Dirichlet(:right, 0.0)]);
        U=[8.0, 0, 0], algorithm=SIMPLEC(), iterations=1, water...)
    makers = [XCALibre.Fields.maker(XCALibre.Maths.gradient(sim.region, sim[n]).result) for n ∈ (:p, :U)]
    initialise!(sim, :U, [10.0, 3.0, 0.0]); XCALibre.Driver.changed_by_hand!(sim.region)
    together = (XCALibre.Maths.current!([XCALibre.Fields.track(m.result) for m ∈ makers]); map(m -> map(copy, XCALibre.Fields.arrays(m.result)), makers))
    foreach(m -> (XCALibre.Maths.forget!(m); XCALibre.Maths.current!(m)), makers)
    @test together == map(m -> XCALibre.Fields.arrays(m.result), makers) && any(!iszero, together[1][1])
    sim = inlet_run((U=[MassFlowInlet(:left, t -> 200.0), Zerogradient(:right)], p=[Zerogradient(:left), Dirichlet(:right, 0.0)]); U=[1.0, 0, 0], algorithm=PISO(), dt=0.01, iterations=50, water...)
    @test all(u -> isapprox(u, [2, 0, 0]; rtol=1e-5), cells(sim, :main, :U))
    fails(ends; kw...) = errmsg(() -> inlet_run(ends; U=[8.0, 0, 0], iterations=1, kw...))
    @test occursin("needs the temperature of the gas", fails((; RESERVOIR..., T=[Zerogradient(:left), Zerogradient(:right)])))
    @test occursin("TotalTemperature on :left is a condition of the temperature", fails((; RESERVOIR..., p=[TotalTemperature(:left, 1.0), Zerogradient(:right)])))
end

# the flow that leaves the front duct comes back into the rear one heated by P
split_duct(P; iterations, kw...) = flow_run(; iterations, core=Core(m -> heat!(m, P), (:inlet, :outlet)), regions=(front=duct(test_mesh_2d(6, 2; lengths=(0.3, 0.1)), (U=[Dirichlet(:left, [50.0, 0, 0])], p=[Zerogradient(:left)], T=[Dirichlet(:left, 300.0)]); U=[50.0, 0, 0]),
        rear=duct(test_mesh_2d(6, 2; lengths=(0.3, 0.1)), (U=[Zerogradient(:right)], p=[Dirichlet(:right, 1e5)], T=[Zerogradient(:right)]); U=[50.0, 0, 0])),
    interfaces=(intake=Interface(:front => :right, :core => :inlet; law=FlowPort(), map=Averaged(weight=MassFlux()), rtol=1e-7),
        exhaust=Interface(:core => :outlet, :rear => :left; law=FlowPort(control=:mass_flow), map=Averaged(), rtol=1e-7)), kw...)
function heat!((; inlet, outlet), P)
    set!(outlet; mdot=inlet.mdot, T0=inlet.T0 + P/(inlet.mdot*CP))
    set!(inlet; p=outlet.p)
end
@testset "a duct split by a component that heats its flow: the rise of the total temperature; restart" begin
    sim = run!(split_duct(2e5; iterations=120))
    (; inlet, outlet) = only(sim.components).model
    ṁ = 1e5/(CP/KAPPA*300)*50*0.1
    @test inlet.mdot ≈ ṁ rtol=1e-4
    T, U = cells(sim, :rear), cells(sim, :rear, :U)
    @test T[end] + sum(abs2, U[end])/2CP ≈ 300 + 50^2/2CP + 2e5/(inlet.mdot*CP) rtol=1e-6
    @test outlet.H - inlet.H ≈ 2e5 rtol=1e-6
    @test all(i -> i.imbalance[end] <= 1e-7, (sim.log.intake, sim.log.exhaust))
    state(sim) = (map(r -> (cells(sim, r), cells(sim, r, :U), cells(sim, r, :p)), (:front, :rear)), sim.log.intake.imbalance)
    directory = shared_dir(TB)
    straight = run!(split_duct(2e5; iterations=8))
    run!(split_duct(2e5; iterations=4, directory, checkpoint=Checkpoint(every=Iterations(4))))
    @test isequal(state(run!(split_duct(2e5; iterations=8, directory, restart=LatestCheckpoint()))), state(straight))
end

TB.name === :cpu && @testset "a gas that loses heat through an ExternalWall: what it loses is what the wall takes" begin
    gas = IdealGas(cp=CP, gamma=1.4, nu=1e-2, kappa=PrandtlNumber(0.7))
    ends = (U=[Dirichlet(:left, [10.0, 0, 0]), Zerogradient(:right)], p=[Zerogradient(:left), Dirichlet(:right, 1e5)],
        T=[Dirichlet(:left, 600.0), Zerogradient(:right), ExternalWall(:top; h=40.0, T_inf=300.0, emissivity=0.9)])
    region = duct(test_mesh_2d(6, 3; lengths=(0.3, 0.1)), ends; U=[10.0, 0, 0], T=600.0, material=gas, sides=(:bottom, :top))
    region = (first(region), (c = last(region); Configuration(; c.algorithm, c.schemes, c.solvers, c.initial, boundaries=(; c.boundaries..., T=[ends.T; ExternalWall(:bottom)]))))
    sim = run!(Simulation(; regions=(; duct=region), output=nothing, directory=shared_dir(TB), time=run_time(iterations=150, tolerance=1e-9)))
    r = sim.regions.duct
    (; faces, boundary_cellsID) = SI.mesh(r)
    energy(patch) = sum(f -> sim[:mdotf][f]*(CP*(Tb(f, patch) - 288.15) + sum(abs2, sim[:Uf][f])/2), SI.patch_faces(r, patch))
    Tb(f, patch) = patch === :left ? 600.0 : sim[:T][boundary_cellsID[f]]
    conducted(patch, T_of) = sum(SI.patch_faces(r, patch)) do f
        k, Tc = CP*sim[:keff][f]/faces[f].delta, sim[:T][boundary_cellsID[f]]
        k*(Tc - T_of(k, Tc))*faces[f].area
    end
    taken = conducted(:top, (k, Tc) -> root(T -> k*(Tc - T) + 40*(300 - T) + 0.9SB*(300^4 - T^4), 300.0, 600.0)) + conducted(:left, (k, Tc) -> 600.0)
    @test taken > 100
    @test -(energy(:left) + energy(:right)) ≈ taken rtol=1e-6
end

# kinematic pressures: an inflow of total pressure 60 against a mass flow of 1 m³/s through 0.1 m², with turbulence
@testset "an incompressible flow through ports: Bernoulli, the turbulence of the inflow" begin
    core = Core(m -> (set!(m.outlet; p0=60.0, k=0.5, omega=100.0); set!(m.inlet; mdot=1.0)), (:inlet, :outlet))
    regions = (; duct=duct(test_mesh_2d(8, 2; lengths=(0.4, 0.1)); U=[8.0, 0, 0], p=0.0, flow=Incompressible(), energy=nothing, material=Newtonian(nu=1e-5),
        turbulence=KOmega(), initial=(k=0.5, omega=100.0, nut=0.005), algorithm=SIMPLEC()))
    sim = run!(flow_run(; regions, core, iterations=150, interfaces=(intake=Interface(:duct => :right, :core => :inlet; law=FlowPort(control=:mass_flow), map=Averaged(weight=MassFlux())),
        exhaust=Interface(:core => :outlet, :duct => :left; law=FlowPort(), map=Averaged()))))
    @test all(u -> isapprox(u, [10, 0, 0]; rtol=1e-5), cells(sim, :duct, :U))
    @test cells(sim, :duct, :p) ≈ fill(10, 16) rtol=1e-3
    k = cells(sim, :duct, :k)
    @test minimum(k) ≈ 0.5*(1 + 0.075*100*0.0375)^(-0.09/0.075) rtol=0.05 # decay in a uniform flow
    @test only(sim.components).model.inlet.k ≈ minimum(k)
end

TB.name === :cpu && @testset "the swirl of a flow that enters, by the mass flow and by the total pressure; errors of FlowPort" begin
    mesh = test_mesh_3d(3, 4, 4; lengths=(0.3, 0.2, 0.2), origin=(0.0, -0.1, -0.1))
    region(; kw...) = (; duct=duct(mesh, (U=[Zerogradient(:right)], p=[Dirichlet(:right, 1e5)], T=[Zerogradient(:right)]); U=[50.0, 0, 0], sides=(:bottom, :top, :front, :back), kw...))
    run(give!, law; regions=region(), iterations=40) = run!(flow_run(; regions, core=Core(give!, (:outlet,)), iterations,
        interfaces=(; exhaust=Interface(:core => :outlet, :duct => :left; law, map=Averaged()))))
    for (control, given) ∈ (:mass_flow => (; mdot=2.0), :pressure => (; p0=1.02e5))
        sim = run(m -> set!(m.outlet; T0=300.0, swirl=0.5, given...), FlowPort(; control, axis=(2, 0, 0)))
        patch = SI.patch_faces(sim.regions.duct, :left)
        Uf, C = sim[:Uf], SI.mesh(sim.regions.duct).faces.centre
        @test all(f -> Uf[f][1] > 0 && dot(Uf[f], normalize(SVector(0, -C[f][3], C[f][2]))) ≈ 0.5*Uf[f][1], patch)
        control === :mass_flow && @test only(sim.components).model.outlet.H ≈ 2CP*(300 - 288.15) rtol=1e-6
    end
    fails(law; give=(p0=1.02e5, T0=300.0), kw...) = errmsg(() -> run(m -> set!(m.outlet; give...), law; iterations=1, kw...))
    @test occursin("`control` is :pressure or :mass_flow", errmsg(() -> FlowPort(control=:speed)))
    @test occursin("gives no `T0` at its port outlet", fails(FlowPort(); give=(; p0=1.02e5)))
    @test occursin("takes", fails(FlowPort(); give=(; mdot=1.0, T0=300.0)))
    @test occursin("joins an Incompressible()", fails(FlowPort(); regions=(; duct=slab_regions().a)))
end

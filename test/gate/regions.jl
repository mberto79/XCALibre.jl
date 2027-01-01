# Regions and interfaces: analytic slabs, one mesh against two, a flow over a plate, three regions with files and restart,
# conditions that read the other side, the contract of a law, the errors of a case. On cuda and mpi one row per kernel
# family; on mpi one region has its one cell on rank 0.
include(joinpath(@__DIR__, "common.jl"))
import XCALibre.Driver as DR
import XCALibre.Simulate as SI
import XCALibre.Distribute as D

on(m) = backend_mesh(TB, m)
barrier() = is_distributed(TB) && D.MPI.Barrier(TB.comm)
root() = !is_distributed(TB) || D.MPI.Comm_rank(TB.comm) == 0
errmsg(f) = try (f(); "") catch e sprint(showerror, e) end
cells(sim, at, n=:T) = host_cells(TB, SI.mesh(DR.find_run(sim, at).region), sim[at => n])
joined(; law=ConjugateHeat(), rtol=1e-10, kw...) = (wall=Interface(:a => :right, :b => :left; law, rtol, kw...),)
coupled(regions, interfaces; iterations, coupling=Monolithic(), directory=shared_dir(TB), output=nothing, dt=nothing, scheme=Euler(), tolerance=4e-10, kw...) =
    Simulation(; regions, interfaces, coupling, directory, output, time=run_time(; dt, iterations, scheme, tolerance), kw...)

# a region with one more condition of T
with((model, c), bc) = (model, Configuration(; c.schemes, c.solvers, c.initial, boundaries=(T=[c.boundaries.T; bc],)))

# NEW SECTION: conduction

@testset "two slabs, conductivity ratio $(kappa[2]/kappa[1]), $(nameof(typeof(coupling))): the analytic temperature and flux" for
        (kappa, coupling) ∈ on_device([((1.0, 1.0), Partitioned(passes=30)), ((1.0, 1.0), Monolithic()), ((1.0, 400.0), Monolithic()), ((100.0, 0.01), Monolithic())], [3])
    sim = run!(coupled(slab_regions(; kappa, on_backend=on), joined(); coupling, iterations=100, monitors=[InterfaceBalance(:wall)]))
    q = 100/(0.5/kappa[1] + 0.3/kappa[2])
    a = host_cells(TB, SI.mesh(sim.regions.a), sim[:a => :T]); b = cells(sim, :b)
    x(L, n) = repeat((0.5:n)*L/n, 3)
    @test sim.status === :converged
    @test sort(a) ≈ sort(400 .- q/kappa[1]*x(0.5, 5)) rtol=1e-9
    @test sort(b) ≈ sort(300 .+ q/kappa[2]*x(0.3, 4)) rtol=1e-9
    @test collect(sim.interfaces[1].fluxes.Q) ≈ [-0.1q, 0.1q] rtol=1e-8 # through a patch of area 0.1
    @test sim.log.wall.imbalance[end] <= 1e-10
    @test coupling isa Partitioned || sim.clock.step <= 3 # the interface takes no iterations
end

TB.name === :cpu && @testset "two slabs of 128 cells across, conductivity ratio $(kappa[2]): a few iterations solve them together" for kappa ∈ ((1.0, 1.0), (1.0, 400.0))
    sim = run!(coupled(slab_regions(; kappa, refine=16), joined(); coupling=Monolithic(rtol=1e-8), iterations=1))
    @test last(sim.log.a.T.solves[end]).iterations <= 8
end

TB.name === :cpu && @testset "two slabs in Float32: the analytic temperature to the tolerance of the coupling" begin
    sim = run!(coupled(slab_regions(kappa=(1.0f0, 4.0f0), float_type=Float32), joined(rtol=1e-5); iterations=60, tolerance=7e-5))
    q = 100/(0.5 + 0.3/4)
    @test sim.status === :converged && eltype(cells(sim, :a)) === Float32
    @test maximum(cells(sim, :a)) ≈ 400 - 0.05q rtol=1e-5
    @test maximum(cells(sim, :b)) ≈ 300 + 0.2625q/4 rtol=1e-5
end

# T is linear in each solid, its slope along the interface that of both and its flux across it too
@testset "an interface oblique to the cells: linear temperatures are exact, conductivity ratio $ratio" for ratio ∈ on_device((1.0, 4.0), [2])
    n = normalize(SVector(1.0, -0.3, 0.0))
    ga = SVector(20.0, -10.0, 0.0)
    gb = ga + (1/ratio - 1)*(ga ⋅ n)*n
    T(g) = (x, t, i) -> 300 + g ⋅ (x - SVector(0.5, 0.0, 0.0))
    part(x, kappa, g, sides) = (Physics(material=ConductingSolid(; rho=1.0, cp=1.0, kappa), energy=Conduction(), domain=on(test_mesh_2d(5, 4; lengths=(0.5, 0.4), origin=(x, 0.0), skew=0.3))),
        Configuration(schemes=(T=Schemes(gradient=LeastSquares()),), boundaries=(T=[DirichletFunction(s, T(g)) for s ∈ sides],), initial=(T=300.0,),
            solvers=(T=SolverSetup(solver=Cg(), preconditioner=Jacobi(), rtol=1e-12, atol=1e-14),)))
    sim = run!(coupled((a=part(0.0, 1.0, ga, (:left, :bottom, :top)), b=part(0.5, ratio, gb, (:right, :bottom, :top))), joined(); iterations=100, tolerance=1e-12,
        monitors=[InterfaceBalance(:wall)]))
    for (at, g) ∈ ((:a, ga), (:b, gb))
        m = SI.mesh(DR.find_run(sim, at).region)
        x = gather_cells(TB, m, m.cell_centre)
        @test cells(sim, at) ≈ [T(g)(c, 0, 0) for c ∈ x] rtol=1e-9
    end
    @test sim.interfaces[1].fluxes.Q[1] ≈ (ga ⋅ n)*0.4*sqrt(1 + 0.3^2) rtol=1e-6
end

# a bar in one mesh and in two regions; coupled in the matrix the split makes no difference, whatever the scheme
function bar(split)
    part(mesh, ends, free) = (Physics(material=ConductingSolid(rho=2.0, cp=3.0, kappa=0.5), energy=Conduction(), domain=mesh),
        Configuration(; schemes=(T=Schemes(),), boundaries=(T=[ends; Zerogradient.(free)],), initial=(T=x -> 300 + 50sin(4x[1]),),
            solvers=(T=SolverSetup(solver=Cg(), preconditioner=Jacobi(), rtol=1e-13, atol=1e-15),)))
    mesh(n, x) = test_mesh_2d(n, 3; lengths=(0.1n, 0.3), origin=(x, 0.0))
    split || return (whole=part(mesh(8, 0.0), [Dirichlet(:left, 350.0), Dirichlet(:right, 300.0)], [:bottom, :top]),)
    (a=part(mesh(5, 0.0), [Dirichlet(:left, 350.0)], [:bottom, :top]), b=part(mesh(3, 0.5), [Dirichlet(:right, 300.0)], [:bottom, :top]))
end
TB.name === :cpu && @testset "a bar in two regions is the bar in one mesh: $(nameof(typeof(scheme)))" for
        scheme ∈ (Euler(), CrankNicolson(), BDF2(), TRBDF2())
    kw = (; iterations=6, dt=2e-2, scheme)
    one = run!(coupled(bar(false), (;); kw...))
    two = run!(coupled(bar(true), joined(); kw...))
    @test all(==(1), two.log.wall.iterations)
    whole = reshape(cells(one, :whole), 8, 3)
    @test vec(whole[1:5, :]) ≈ cells(two, :a) rtol=1e-10
    @test vec(whole[6:8, :]) ≈ cells(two, :b) rtol=1e-10
end

# NEW SECTION: a flow over a solid

tight(solver, relax) = SolverSetup(; preconditioner=Jacobi(), solver, relax, rtol=1e-10, atol=1e-14)
function plate(; kappa=1.0, bottom=Dirichlet(:bottom, 340.0))
    mesh = on(test_mesh_2d(12, 4; lengths=(0.06, 0.01), origin=(0.0, -0.01)))
    Physics(; material=ConductingSolid(; rho=100.0, cp=100.0, kappa), energy=Conduction(), domain=mesh),
        Configuration(schemes=(T=Schemes(),), solvers=(T=tight(Cg(), 1.0),), initial=(T=300.0,),
            boundaries=(T=[Zerogradient(:left), Zerogradient(:right), bottom],))
end
function duct(; energy=SensibleEnthalpy(Tref=288.15), wall=[], steady=true, divergence=Upwind(), skew=0.0)
    mesh = on(test_mesh_2d(12, 6; lengths=(0.06, 0.02), skew))
    s, r = Schemes(; divergence), steady ? 0.7 : 1.0
    Physics(; flow=WeaklyCompressible(), material=IdealGas(cp=1005.0, gamma=1.4, nu=1e-4, kappa=PrandtlNumber(0.7)), energy, domain=mesh),
        Configuration(schemes=(U=s, p=Schemes(), T=s), initial=(U=[1.0, 0, 0], p=1e5, T=300.0, rho=1e5/287/300),
            solvers=(U=tight(Bicgstab(), r), p=tight(Cg(), steady ? 0.3 : 1.0), T=tight(Bicgstab(), r)),
            boundaries=(U=[Dirichlet(:left, [1.0, 0, 0]), Extrapolated(:right), Wall(:bottom, [0.0, 0, 0]), Symmetry(:top)],
                p=[Extrapolated(:left), Dirichlet(:right, 1e5), Wall(:bottom), Symmetry(:top)],
                T=[Dirichlet(:left, 300.0), Extrapolated(:right), Symmetry(:top), wall...]))
end
# the heat a flow entering at 300 K carries out: ∑ ṁ(h + K) - keff ∂h/∂n over the inlet and the outlet
function enthalpy_out(r)
    m = SI.mesh(r)
    (; he, mdotf, keff, U) = r.fields
    K = sum(c -> Array(c.values).^2, (U.x, U.y, U.z))/2
    out(patch, h, k) = (f = SI.patch_faces(r, patch); on(a) = Array(a)[f]; c = on(m.boundary_cellsID); hc = Array(he.values)[c];
        sum(on(mdotf.values).*(something(h, hc) .+ something(k, K[c])) .- on(keff.values).*(something(h, hc) .- hc)./on(m.faces.delta).*on(m.faces.area); init=0.0))
    SI.allreduce_sum(r, out(:left, 1005.0*(300.0 - 288.15), 0.5) + out(:right, nothing, nothing))
end

@testset "a channel over a heated plate, $(nameof(typeof(energy))), kappa = $kappa: the heat into the plate is that into the flow" for
        (energy, kappa) ∈ on_device([(SensibleEnthalpy(Tref=288.15), 0.1), (SensibleEnthalpy(Tref=288.15), 400.0), (InternalEnergy(Tref=288.15), 1.0)], [1])
    sim = run!(coupled((fluid=duct(; energy), solid=plate(; kappa)), (heated=Interface(:fluid => :bottom, :solid => :top; law=ConjugateHeat(), rtol=1e-8),);
        iterations=400))
    Q = sim.interfaces[1].fluxes.Q
    T = cells(sim, :solid)[1:12] # the row on the heated side
    @test sim.status === :converged
    @test Q[1] ≈ -Q[2] rtol=1e-7
    @test sum(kappa*(340 .- T)/0.00125)*0.005 ≈ Q[1] rtol=1e-6
    energy isa SensibleEnthalpy && @test Q[1] ≈ enthalpy_out(sim.regions.fluid) rtol=1e-6
    is_distributed(TB) && return
    wall = map(s -> Array(SI.values_on_patch(s, :T).values), only(sim.interfaces).sides)
    @test wall[1] ≈ wall[2] rtol=1e-8 # one surface temperature
    @test all(iszero, Array(SI.values_on_patch(only(sim.interfaces).sides[1], :mdotf).values)) # a face field, at the faces of the wall
    (; he, keff) = sim.regions.fluid.fields
    faces = SI.patch_faces(sim.regions.fluid, :bottom)
    h = Array(SI.values_on_patch(only(sim.interfaces).sides[1], :he).values)
    @test sum(Array(keff.values)[faces].*(h .- Array(he.values)[1:12]))/0.02*12*0.005 ≈ Q[1] rtol=1e-6
end

# the flux that one side sends is the one its equation has at the wall, though the cells are oblique to it and the scheme reads a gradient too
TB.name === :cpu && @testset "a channel of oblique cells over a heated plate, $divergence: what the flow takes in leaves the plate" for divergence ∈ (LinearUpwind(), Limited(LinearUpwind()))
    sim = run!(coupled((fluid=duct(; divergence, skew=0.3), solid=plate()), (heated=Interface(:fluid => :bottom, :solid => :top; law=ConjugateHeat(), rtol=1e-8),); iterations=600))
    Q = sim.interfaces[1].fluxes.Q
    @test sim.status === :converged
    @test Q[1] ≈ -Q[2] rtol=1e-7
    r = sim.regions.fluid
    F = own_fluxes!(FaceScalarField(SI.mesh(r)), only(e for e ∈ r.equations if e.unknown === r.fields.he))
    @test Q[1] ≈ -sum(F.values[SI.patch_faces(r, :bottom)]) rtol=1e-6
end

# NEW SECTION: three regions, their files and restart

function layers(; left=Dirichlet(:left, 400.0))
    part(k, mesh, ends, free) = (Physics(material=ConductingSolid(rho=1.0, cp=1.0, kappa=k), energy=Conduction(), domain=mesh),
        Configuration(; schemes=(T=Schemes(),), boundaries=(T=[ends; Zerogradient.(free)],), initial=(T=300.0,),
            solvers=(T=SolverSetup(solver=Cg(), preconditioner=Jacobi(), rtol=1e-12, atol=1e-14),)))
    mesh(n, x) = on(test_mesh_2d(n, 1; lengths=(0.1n, 0.1), origin=(x, 0.0)))
    (core=part(1.0, mesh(4, 0.0), [left], [:bottom, :top]),
        joint=part(0.1, mesh(1, 0.4), [], [:bottom, :top]),
        shell=part(10.0, mesh(3, 0.5), [Dirichlet(:right, 300.0)], [:bottom, :top]))
end
const JOINTS = (inner=Interface(:core => :right, :joint => :left; law=ConjugateHeat(), rtol=1e-8),
    outer=Interface(:joint => :right, :shell => :left; law=ConjugateHeat(), rtol=1e-8))
layered(; regions=layers(), output=nothing, iterations=6, dt=5e-3, scheme=CrankNicolson(), kw...) = coupled(regions, JOINTS; iterations, dt, scheme, output,
    monitors=[InterfaceBalance(:outer), :core => FieldMinMax(:T; every=Iterations(2)), :joint => FieldMinMax(:T; every=Iterations(2))], kw...)
state(sim) = [n => map(Array, XCALibre.Fields.arrays(f)) for r ∈ sim.regions for (n, f) ∈ SI.state_fields(r)]

@testset "three regions, two interfaces: a restart continues as the uninterrupted run; files by region" begin
    straight, split = shared_dir(TB), shared_dir(TB)
    sim = run!(layered(output=Output(every=Iterations(3)), directory=straight, checkpoint=Checkpoint(every=Iterations(3))))
    @test all(i -> i.imbalance <= 1e-8, sim.interfaces) && sim.log.inner.step == 1:6
    @test 300 < maximum(cells(sim, :joint)) < maximum(cells(sim, :core)) < 400
    sim1 = start_run!(layered(output=Output(every=Iterations(3)), directory=split, checkpoint=Checkpoint(every=Iterations(3))))
    foreach(_ -> step!(sim1), 1:3)
    s, at3 = snapshot(sim1), state(sim1)
    step!(sim1)
    at4 = state(sim1)
    @test (restore!(sim1, s); isequal(state(sim1), at3))
    @test (step!(sim1); isequal(state(sim1), at4))
    restore!(sim1, s)
    finish!(sim1)
    sim2 = run!(layered(output=Output(every=Iterations(3)), directory=split, restart=LatestCheckpoint()))
    @test isequal(state(sim2), state(sim))
    @test sim2.log.inner.imbalance == sim.log.inner.imbalance && sim2.log.outer.iterations == sim.log.outer.iterations
    barrier()
    root() || return
    series = ["outer/balance.csv", "core/fieldminmax_T.csv", "joint/fieldminmax_T.csv", "core/residuals.csv", "shell/residuals.csv"]
    @test all(f -> read(joinpath(straight, "postProcessing", f)) == read(joinpath(split, "postProcessing", f)), series)
    @test occursin("joint", read(joinpath(straight, "results", first(filter(endswith(".vtm"), readdir(joinpath(straight, "results"))))), String))
end

TB.name === :cpu && @testset "a chain of three regions solved together in any order takes three iterations: $order" for order ∈ ((:core, :joint, :shell), (:joint, :core, :shell), (:core, :shell, :joint))
    sim = run!(layered(regions=NamedTuple{order}(layers()), coupling=Monolithic(rtol=1e-10), dt=10.0, iterations=1))
    @test last(sim.log.core.T.solves[end]).iterations <= 3 # the elimination between regions of one row of cells is exact
end

@testset "OpenFOAM output by region is a restart source" begin
    dir = shared_dir(TB)
    a = run!(layered(output=Output(format=OpenFOAM(), every=Iterations(6)), directory=dir))
    TB.name === :cpu && @test all(r -> isfile(joinpath(dir, "results", "constant", r, "polyMesh", "points")) &&
        count(isfile, joinpath.(readdir(joinpath(dir, "results"); join=true), r, "T")) == 1, ("core", "joint", "shell"))
    b = layered(directory=dir, output=Output(format=OpenFOAM(), every=Iterations(6)), restart=a.clock.time, iterations=7)
    @test (start_run!(b); all(n -> cells(b, n) == cells(a, n), (:core, :joint, :shell)) && b.clock.step == 6)
    step!(b)
    @test all(n -> all(cells(b, n) .> cells(a, n)), (:core, :joint, :shell)) # still heating up
    finish!(b)
end

pulse(x, t, i) = 350 + 50*tanh((t - 0.03)/0.002)
@testset "a step rejected for its error is taken again by every region, without a trace" begin
    case() = start_run!(layered(regions=layers(left=DirichletFunction(:left, pulse)), scheme=TRBDF2(), dt=Adaptive(initial=2e-3, tolerance=1e-3), iterations=25))
    sim, times = case(), [0.0]
    while sim.status === :running; step!(sim); push!(times, sim.clock.time); end
    alone = case()
    foreach(dt -> step!(alone; dt), diff(times))
    rejected = [r.algorithm.dt_control.error.rejected for r ∈ sim.runs]
    @test allequal(rejected) && first(rejected) > 0
    foreach(finish!, (sim, alone))
    @test all(n -> isapprox(cells(alone, n), cells(sim, n); rtol=1e-8), (:core, :joint, :shell))
end

# NEW SECTION: regions without a law between them

TB.name === :cpu && @testset "regions without an interface are runs of their own on one clock" begin
    kw = (; iterations=4, dt=Adaptive(initial=1e-4, max_courant=0.3))
    wall = [Dirichlet(:bottom, 320.0)]
    solid = with(plate(), Dirichlet(:top, 300.0))
    both = run!(coupled((; solid, fluid=duct(; wall, steady=false)), (;); kw...))
    flow = run!(coupled((fluid=duct(; wall, steady=false),), (;); kw...))
    @test both.clock.time == flow.clock.time && cells(both, :fluid) == cells(flow, :fluid) && cells(both, :fluid, :U) == cells(flow, :fluid, :U)
end

struct StepCap <: AbstractModel
    dt::Float64
end
XCALibre.ModelFramework.update!(::XCALibre.ModelFramework.Bound{StepCap}) = nothing
XCALibre.ModelFramework.max_dt(m::XCALibre.ModelFramework.Bound{StepCap}) = m.params.dt
TB.name === :cpu && @testset "the first step is the smallest any region allows; describe names regions and interfaces" begin
    (; a, b) = slab_regions()
    (; material, energy, domain) = first(b)
    sim = coupled((; a, b=(Physics(; material, energy, domain, models=(StepCap(5e-4),)), last(b))), joined(); iterations=2, dt=1e-3,
        monitors=[InterfaceBalance(:wall)])
    @test occursin("2 regions", string(describe(sim))) && occursin("wall a.right - b.left, ConjugateHeat", sprint(show, MIME("text/plain"), describe(sim)))
    @test run!(sim).clock.time ≈ 1e-3
end

# the value of a field on the other side, copied
struct Follows{P,F} <: AbstractBoundary
    patch::P
    beyond::F
end
Follows(patch, field::Symbol) = Follows(patch, other_side(field))
@maths XCALibre.boundary_law((; beyond)::Follows) = Value(beyond)

@testset "other_side: a condition reads the face values of the other region" begin
    regions = slab_regions(; kappa=(1.0, 1.0), on_backend=on)
    regions = (a=with(regions.a, Neumann(:right, -20.0)), b=with(regions.b, Follows(:left, :T)))
    sim = run!(coupled(regions, joined(law=nothing); iterations=5))
    a, b = only(sim.interfaces).sides
    @test all(≈(390.0), Array(SI.values_on_patch(a, :T).values))
    @test all(≈(390.0), Array(last(only(b.received)).values)) # on ranks, not where they were sent from
    @test maximum(cells(sim, :b)) ≈ 300 + 90*3.5/4 rtol=1e-9
end

@testset "conditions that follow each other across an interface repeat after restore! and restart" begin
    slabs = slab_regions(; on_backend=on)
    regions = (a=with(slabs.a, Follows(:right, :T)), b=with(slabs.b, Follows(:left, :T)))
    dir = shared_dir(TB)
    case(; iterations=5, kw...) = coupled(regions, joined(law=nothing); iterations, dt=1e-2, coupling=Partitioned(), directory=dir, kw...)
    sim = start_run!(case())
    foreach(_ -> step!(sim), 1:3)
    s = snapshot(sim)
    foreach(_ -> step!(sim), 1:2)
    at5 = state(sim)
    @test (restore!(sim, s); step!(sim); step!(sim); isequal(state(sim), at5))
    finish!(sim)
    run!(case(iterations=3, checkpoint=Checkpoint(every=Iterations(3))))
    @test isequal(state(run!(case(restart=LatestCheckpoint()))), at5)
end

# NEW SECTION: the contract and the errors of a case

TB.name === :cpu && @testset "the interface contract" begin
    test_interface(ConjugateHeat())
end

TB.name === :cpu && @testset "errors of a case with regions name what is wrong" begin
    slabs = slab_regions()
    bind(; regions=slabs, interfaces=joined(), kw...) = errmsg(() -> coupled(regions, interfaces; iterations=1, kw...))
    solid(kappa) = (Physics(material=ConductingSolid(; rho=1.0, cp=1.0, kappa), energy=Conduction(), domain=first(slabs.a).domain), last(slabs.a))
    far = (Physics(material=ConductingSolid(rho=1.0, cp=1.0, kappa=1.0), energy=Conduction(), domain=test_mesh_2d(4, 5; lengths=(0.3, 0.1), origin=(0.5, 0.0))), last(slabs.b))
    turn = Cartesian([cospi(1/6), sinpi(1/6), 0], [-sinpi(1/6), cospi(1/6), 0])
    @test occursin("has no patch :rigth", bind(interfaces=(wall=Interface(:a => :rigth, :b => :left; law=ConjugateHeat()),)))
    @test occursin("the region c", bind(interfaces=(wall=Interface(:a => :right, :c => :left; law=ConjugateHeat()),)))
    @test occursin("two patches of the region a", bind(interfaces=(wall=Interface(:a => :right, :a => :left; law=ConjugateHeat()),)))
    @test occursin("share one set of names", bind(interfaces=(a=joined().wall,)))
    @test occursin("remove the condition", bind(regions=(; slabs.a, b=with(slabs.b, Dirichlet(:left, 300.0)))))
    @test occursin("3 of 3 faces have no face of the other patch", bind(regions=(; slabs.a, b=far)))
    @test occursin("aligned with the normal", bind(regions=(a=solid(Orthotropic(1.0, 5.0, 1.0; axes=turn)), slabs.b)))
    @test bind(regions=(a=solid(Orthotropic(1.0, 5.0, 1.0)), slabs.b)) == ""
    @test occursin("no interface", bind(interfaces=(;), regions=(a=with(slabs.a, Zerogradient(:right)), b=with(slabs.b, Follows(:left, :T)))))
    @test occursin("not a field of the region a", bind(interfaces=joined(law=nothing), regions=(a=with(slabs.a, Zerogradient(:right)),
        b=with(slabs.b, Follows(:left, :U)))))
    sim = coupled(slabs, joined(); iterations=1)
    @test occursin(r"a.*b", errmsg(() -> sim[:T])) # which region
end

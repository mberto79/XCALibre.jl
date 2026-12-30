# Algorithms: face-flux reconstruction (boundary faces, 2D and 3D) and potential flow (continuity, exact solution, pref
# on the same global cell) on every backend; periodic face-flux conservation off MPI; Δt-independent steady state
# (coarse run off the CPU equal to serial), non-orthogonal flux balance and graded-mesh stability on the CPU.
include(joinpath(@__DIR__, "common.jl"))
include(joinpath(@__DIR__, "cases.jl"))
import Accessors

tight12(solver) = SolverSetup(solver=solver, preconditioner=Jacobi(), rtol=1e-12, atol=1e-15)
patch(mesh, name) = mesh.boundaries[findfirst(b -> b.name === name, mesh.boundaries)].IDs_range
host_faces(f) = [SVector(c...) for c ∈ zip(Array(f.x.values), Array(f.y.values), Array(f.z.values))]

# largest net cell outflow of a face mass flux relative to the largest face flux; host mesh, face normals out of owner
function imbalance(mesh, mdot)
    mdot = Array(mdot)
    net = zeros(length(mesh.cell_volume))
    for (fID, (c1, c2)) ∈ enumerate(mesh.face_ownerCells)
        net[c1] += mdot[fID]
        c1 == c2 || (net[c2] -= mdot[fID])
    end
    maximum(abs, net)/maximum(abs, mdot)
end

# NEW SECTION: potential flow
# jittered 3D channel, inflow and outflow fixed at [1, 0, 0], periodic bottom-top, slip back-front: U ≡ [1, 0, 0] is exact;
# the potential is fixed nowhere, so pref pins a reference cell, the same global cell on every rank
const PF = test_mesh_3d(6, 4, 3; jitter=0.15)
const PF_U = [1.0, 0.0, 0.0]

function pflow(tb; U0=PF_U, kw...)
    m = backend_mesh(tb, PF; periodic_patches=[(:bottom, :top)])
    model = Physics(flow=Incompressible(), material=Newtonian(nu=1e-3), domain=m)
    sides = (Slip(:back), Slip(:front))
    bcs = (U=[Dirichlet(:left, PF_U), Dirichlet(:right, PF_U), Periodic(:bottom, :top), sides...],
        p=[Zerogradient(:left), Zerogradient(:right), Periodic(:bottom, :top), sides...])
    p = SolverSetup(solver=Cg(), preconditioner=Jacobi(), rtol=1e-10, atol=1e-14)
    config = Configuration(solvers=(U=p, p=p), schemes=(U=Schemes(), p=Schemes(gradient=Gauss())), boundaries=bcs,
        initial=(U=U0, p=0.0))
    sim = Simulation(model, config; time=Steady(iterations=1), output=nothing)
    # the operation `initial = (U = PotentialFlow(),)` runs, with its result
    r = XCALibre.Solvers.potential_flow!(sim.region.models, sim.region.numerics; ncorrectors=10, pref=0.0, kw...)
    m, sim, r, host_cells(tb, m, sim[:U])
end

# U and the potential, which depends on the pinned cell
pflow_state(tb) = ((m, _, r, U) = pflow(tb); [SVector(u..., ϕ) for (u, ϕ) ∈ zip(U, gather_cells(tb, m, r.potential))])

@testset "potential flow from rest: continuity, boundary values, pref" begin
    U = [SVector(s[1], s[2], s[3]) for s ∈ on_backend(pflow_state; rtol=1e-8)]
    m, sim, r, _ = pflow(TB; U0=[-3.0, 2.0, 5.0])
    @test r.residual < 1e-5 # before the last corrector's solve
    @test maxdiff(host_cells(TB, m, sim[:U]), U) < 1e-8 # from rest: the initial field does not matter
    # reconstruct! zeroes a cell it finds rank deficient, which the face values and flux cannot show
    @test all(u -> u[1] != 0, U)
    @test sum(u -> u[1], U)/length(U) ≈ 1 atol=1e-2
    if !is_distributed(TB)
        @test imbalance(PF, r.flux.values) < 1e-9
        Uf = host_faces(sim[:Uf])
        @test all(≈(SVector(PF_U...)), Uf[patch(PF, :left)])
        @test all(f -> abs(Uf[f]⋅PF.face_normal[f]) < 1e-12, [patch(PF, :back); patch(PF, :front)])
    end
end

@testset "potential flow preserves the exact solution" begin
    m, sim, r, U = pflow(TB; from_rest=false)
    @test r.residual < 1e-8
    @test maxdiff(U, Iterators.repeated(SVector(PF_U...))) < 1e-10
end

# NEW SECTION: periodic face flux (no distributed path: every cell of the strip is in a periodic pair)
# two cells across: each cell's periodic partner is also its interior neighbour, so the matrix entry of the pair holds
# both faces; the periodic face correction must use its own face coefficient (the matrix entry missed continuity by 13%)
if !is_distributed(TB)
    @testset "periodic face flux, two cells across" begin
        mesh = test_mesh_2d(2, 16)
        m = backend_mesh(TB, mesh)
        model = Physics(flow=Incompressible(), material=Newtonian(nu=0.05), domain=m)
        w, per = [0.0, 0.0, 0.0], Periodic(:left, :right)
        config = Configuration(algorithm=PISO(pref=0.0), solvers=(U=tight12(Bicgstab()), p=tight12(Cg())),
            schemes=(U=Schemes(), p=Schemes()), boundaries=(U=[per, Wall(:bottom, w), Wall(:top, w)],
            p=[per, Wall(:bottom), Wall(:top)]), initial=(p=0.0, U=x -> SVector(0.0, x[1] < 0.5 ? 0.1 : -0.1, 0.0))) # needs ∂p/∂x
        sim = run!(Simulation(model, config; time=Transient(dt=0.01, iterations=1), output=nothing))
        @test maximum(abs, Array(sim[:p].values)) > 1 # the case does exercise the pressure
        @test imbalance(mesh, sim.algorithm.phif.values) < 1e-10
    end
end

# a box stirred by a force that repeats every quarter turn, whole or a quarter of it with a rotational `Periodic`
about_z(θ) = ((s, c) = sincos(θ); SMatrix{3,3}(c, s, 0, -s, c, 0, 0, 0, 1))
twisted(mesh) = (mesh.node_coords .= [about_z(0.4*(x[1]^2 + x[2]^2))*x for x ∈ mesh.node_coords]; compute_geometry!(mesh))
const QUARTER, BOX = twisted(test_mesh_2d(6, 6)), twisted(test_mesh_2d(12, 12; lengths=(2.0, 2.0), origin=(-1.0, -1.0)))
const FOURFOLD = x -> x[1]^4 - 6x[1]^2*x[2]^2 + x[2]^4
stir(x, t) = (3 + 2FOURFOLD(x))*SVector(-x[2], x[1], 0.0)
const REST = [0.0, 0.0, 0.0]
# the physics, scalars (conditions at the walls, initial values) and unknowns of each kind of flow
stirred_case(::Union{SIMPLE,SIMPLEC,PISO}) = (flow=Incompressible(), material=Newtonian(nu=0.05), sources=(U=(stir,),)), (p=(Zerogradient, 0.0),), (:p,)
stirred_case(::Godunov) = (flow=Compressible(), material=IdealGas(cp=3.5, gamma=1.4, nu=0.02, kappa=PrandtlNumber(0.7)), energy=TotalEnergy(), sources=(rhoU=(stir,),)),
    (p=(Zerogradient, 1/1.4), T=(w -> Dirichlet(w, 0.8), 1/1.4)), ()
stirred_case(::VOFPISO) = (flow=VOF(gravity=(0.0, 0.0, -9.81)), sources=(U=(stir,),),
        material=TwoPhaseMixture(tracked=:a, sigma=0.05, a=Newtonian(mu=0.05, rho=2.0), b=Newtonian(mu=0.05, rho=1.0))),
    (p_rgh=(Zerogradient, 0.0), alpha=(Zerogradient, x -> x[1]^2 + x[2]^2 + 0.3FOURFOLD(x) < 0.6 ? 1.0 : 0.0)), (:p_rgh,)
stirred_case(::FilmPISO) = (flow=EFM(sigma=0.07, beta=1, theta_m=75, gravity=(0.0, 0.0, -9.81)), material=Newtonian(nu=1e-3, rho=1000.0)),
    (h=(Zerogradient, x -> 1e-3*(2 + FOURFOLD(x))),), (:h,)
function stirred(tb, quarter, algorithm, time)
    physics, scalars, solved = stirred_case(algorithm)
    turn, mesh = Periodic(:bottom, :left; axis=(0, 0, 1)), quarter ? QUARTER : BOX
    m = backend_mesh(tb, mesh; periodic_patches=quarter ? [turn] : [])
    on(bc) = quarter ? [bc(:right), bc(:top), turn] : bc.([:right, :top, :left, :bottom])
    boundaries = (U=on(w -> Wall(w, REST)), map(v -> on(first(v)), scalars)...)
    second = Schemes(divergence=LinearUpwind())
    solvers = algorithm isa Godunov ? (W=tight12(Bicgstab()),) :
        (U=SolverSetup(solver=Bicgstab(), preconditioner=Jacobi(), relax=time isa Steady ? 0.8 : 1.0, rtol=1e-12), NamedTuple{solved}(map(n -> tight12(n === :h ? Bicgstab() : Cg()), solved))...)
    schemes = (default=Schemes(), (algorithm isa Godunov ? (;) : (U=second,))...)
    initial = (U=REST, map(last, scalars)...)
    sim = run!(Simulation(Physics(; physics..., domain=m), Configuration(; algorithm, solvers, schemes, boundaries, initial); time, output=nothing))
    φ = host_cells(tb, m, sim[first(keys(scalars))])
    host_cells(tb, m, sim[:U]), algorithm isa FilmPISO ? φ : φ .- sum(φ .* mesh.cell_volume)/sum(mesh.cell_volume)
end
@testset "a quarter of a stirred box is the whole box: $(nameof(typeof(algorithm)))" for (algorithm, time, tol) ∈ on_device((
        (SIMPLEC(pref=0.0), Steady(iterations=600, stop_when=Converged(1e-9)), 1e-7),
        (PISO(pref=0.0), Transient(BDF2(); dt=0.01, iterations=5, outer_loops=4), 1e-5),
        (Godunov(flux=HLLC()), Transient(BDF2(); dt=0.1, iterations=3, outer_loops=2), 1e-9),
        (VOFPISO(pref=0.0, ncorrectors=1), Transient(dt=0.01, iterations=3, outer_loops=6), 1e-5),
        (FilmPISO(), Transient(dt=1e-3, iterations=5), 1e-5)), [1, 3, 5])
    U, p = on_backend(tb -> stirred(tb, true, algorithm, time); rtol=1e-6)
    if TB.name === :cpu
        Uw, pw = stirred(SERIAL, false, algorithm, time)
        for R ∈ (about_z(k*π/2) for k ∈ 0:3)
            cells = [argmin(j -> norm(BOX.cell_centre[j] - R*x), eachindex(BOX.cells)) for x ∈ QUARTER.cell_centre]
            @test maxdiff(Ref(R) .* U, Uw[cells]) < tol*scale(U) && maxdiff(p, pw[cells]) < tol*scale(p)
        end
    end
end

# multiphase and film properties are maths: cpu only (the vof, mixture and film fingerprints show the device matches)
if TB.name === :cpu
    # p_rgh's correction acts on the joint face jump of p_rgh, gh ρ and σκ α, zero in hydrostatic balance
    @testset "flat interface at rest on a sheared mesh with ncorrectors" begin
        mesh = test_mesh_2d(8, 8; lengths=(0.1, 0.1), skew=0.5)
        model, config, kw = multiphase(TB; iterations=5, mesh, sigma=0.0, alpha=(x, y, z) -> y < 0.05 ? 1.0 : 0.0,
            initial=(p_rgh=x -> x[2] < 0.05 ? 9.81*0.05*(1000 - 1.2) : 0.0,), algorithm=(ncorrectors=2,))
        sim = cd(() -> run!(Simulation(model, config; kw...)), mktempdir())
        @test maximum(norm, host_cells(TB, model.domain, sim[:U])) < 1e-12
    end

    # the low-order alpha flux of a periodic pair is upwind: water leaving through the seam into air stays ≤ 1
    @testset "VOF alpha bounded across a periodic seam" begin
        model, config, kw = multiphase(TB; iterations=5, periodic=true)
        sim = cd(() -> run!(Simulation(model, config; kw...)), mktempdir())
        @test all(a -> -1e-12 ≤ a ≤ 1 + 1e-12, Array(sim[:alpha].values))
    end

    # every pass of a step starts alpha from the step's old(alpha) and U from old(U): passes do not compound (one pass: fingerprints)
    @testset "multiphase outer passes start from old(alpha) ($name)" for (name, mixture) ∈ (("VOF", false), ("mixture", true))
        model, config, kw = multiphase(TB; iterations=2, mixture, outer_loops=2)
        sim = Simulation(model, config; kw...)
        alpha = sim[:alpha]
        cd(mktempdir()) do
            start_run!(sim)
            step!(sim)
            a1 = copy(alpha.values)
            step!(sim)
            finish!(sim)
            (; start, work) = solved(sim, :alpha).method
            @test start.values == a1 && alpha.values != a1
            @test maxdiff(Array(alpha.values), Array(@. (work.N.values - work.gain.values)/work.D.values)) < 1e-15
            @test all(a -> -1e-12 ≤ a ≤ 1 + 1e-12, Array(alpha.values))
        end
        # U's Time term reads old(U): one step of two passes stays near one step, not two (VOF 0.22, mixture 4e-6)
        U(n, passes) = (c = multiphase(TB; iterations=n, mixture, outer_loops=passes);
            host_cells(TB, c[1].domain, cd(() -> run!(Simulation(c[1], c[2]; c[3]...)), mktempdir())[:U]))
        U1 = U(1, 1)
        @test maxdiff(U(1, 2), U1) < 0.5*maxdiff(U(2, 1), U1)
    end

    # the grains come with the drift flux and the fluid against it, whatever the sign of the mass flux
    @testset "each phase of a mixture is upwind by its own direction in the drift" begin
        mesh = test_mesh_2d(4, 4; lengths=(0.1, 0.1))
        model, config, kw = multiphase(TB; iterations=1, mesh, mixture=true)
        sim = Simulation(model, config; kw...)
        αh = [0.1 + 0.8i/length(mesh.cells) for i ∈ eachindex(mesh.cells)]
        copyto!(sim[:alpha].values, αh)
        fill!(sim.algorithm.drift_flux.values, 1.0)
        foreach(XCALibre.Fields.wrote!, (sim[:alpha], sim.algorithm.drift_flux))
        flux = XCALibre.Maths.refresh_reads!(sim.region, only(t.flux for t ∈ solved(sim, :alpha).eqn.model.terms if XCALibre.Equations._kind(t) === :FaceFlux))
        inner = [c1 != c2 for (c1, c2) ∈ mesh.faces.ownerCells]
        @test [flux[f] for f ∈ eachindex(mesh.faces)][inner] ≈ [-(1 - αh[c1])*αh[c2] for (c1, c2) ∈ mesh.faces.ownerCells[inner]]
    end

    # the mass flux of the momentum equation is that of the density: a flow of uniform velocity along x keeps it while its grains settle
    @testset "$name carried along x: mass of the mixture kept, uniform velocity kept" for (name, mixture) ∈ (("VOF", false), ("mixture", true))
        model, config, kw = multiphase(TB; iterations=1, mixture, periodic=true, closed=true, sigma=0.0, mesh=test_mesh_2d(4, 8; lengths=(0.05, 0.1)),
            alpha=(x, y, z) -> mixture ? 0.8 : y < 0.05 ? 1.0 : 0.0, initial=(U=[1.0, 0.0, 0.0],), algorithm=(pref=0.0,))
        slip = [bc isa Wall ? Slip(bc.patch) : bc for bc ∈ config.boundaries.U]
        config = Configuration(; config.algorithm, config.solvers, config.schemes, boundaries=(; config.boundaries..., U=slip), config.initial)
        sim = start_run!(Simulation(model, config; kw...))
        ρ0 = Array(sim[:rho].values)
        step!(sim)
        divF = ScalarField(model.domain)
        div!(divF, sim[:mdotf], model.domain)
        dρdt = (Array(sim[:rho].values) .- ρ0) ./ 1e-4
        mixture && @test maximum(abs, dρdt) > 1 # they settle
        @test maximum(abs, dρdt .+ Array(divF.values)) < 1e-9*2500/1e-4
        @test maximum(abs, Array(sim[:U].x.values) .- 1) < 1e-10
        finish!(sim)
    end

    # nothing crosses a closed column: the volume is at rest, and U, the velocity of the mass, is that of the grains that settle
    @testset "grains settle in a closed column: no volume flux, U = α(1 - α)(ρ₂ - ρ₁)/ρ Ur" begin
        model, config, kw = multiphase(TB; iterations=20, mixture=true, closed=true, mesh=test_mesh_2d(1, 16; lengths=(0.01, 0.1)), alpha=(x, y, z) -> 0.8, algorithm=(pref=0.0,))
        slip = [Slip(bc.patch) for bc ∈ config.boundaries.U]
        config = Configuration(; config.algorithm, config.solvers, config.schemes, boundaries=(; config.boundaries..., U=slip), config.initial)
        sim = cd(() -> run!(Simulation(model, config; kw...)), mktempdir())
        U, Ur, α, ρ = (φ.values[8] for φ ∈ (sim[:U].y, sim.algorithm.Ur.y, sim[:alpha], sim[:rho]))
        @test maximum(abs, sim[:phif].values) < 1e-12*abs(U)
        @test U ≈ α*(1 - α)*(2500 - 1000)/ρ*Ur rtol=1e-9
    end

    @testset "$name between two fixed pressures: U = Δt Δp/(ρL) in every cell, those at the ends too" for (name, algorithm, flow, material) ∈ (
            ("VOF", VOFPISO(), VOF(gravity=(0.0, 0.0, 0.0)), TwoPhaseMixture(tracked=:a, a=Newtonian(mu=0.0, rho=1000.0), b=Newtonian(mu=0.0, rho=1.0), sigma=0.0)),
            ("mixture", DriftFluxPISO(), DriftFlux(gravity=(0.0, 0.0, 0.0), diameter=1e-4), TwoPhaseMixture(tracked=:a, a=Newtonian(mu=1e-9, rho=1000.0), b=Newtonian(mu=1e-9, rho=1.0))))
        sides(ends) = [ends..., Symmetry(:bottom), Symmetry(:top)]
        free = [Zerogradient(:left), Zerogradient(:right)]
        config = Configuration(; algorithm, solvers=(U=tight12(Bicgstab()), p_rgh=tight12(Cg()), alpha=tight12(Bicgstab())),
            schemes=(U=Schemes(), p_rgh=Schemes(), alpha=Schemes()), initial=(U=[0.0, 0.0, 0.0], p_rgh=0.0, alpha=1.0),
            boundaries=(U=sides(free), alpha=sides(free), p_rgh=sides([Dirichlet(:left, 8.0), Dirichlet(:right, 0.0)])))
        sim = run!(Simulation(Physics(; flow, material, domain=test_mesh_2d(8, 3; lengths=(0.08, 0.03))), config; time=Transient(dt=1e-3, iterations=1), output=nothing))
        @test all(≈(1e-4; rtol=1e-6), sim[:U].x.values)
    end

    # gravity, surface tension, alpha transport and mixture drift act across a periodic pair as across an interior
    # face: on a uniform mesh a water column cut by the seam moves as the same column two cells away, gravity along the
    # shift included (p is periodic there, p_rgh is not: a closed box, as a fixed p_rgh depends on x)
    @testset "$name column across a periodic seam moves as away from it, g = $gravity" for
            (name, mixture) ∈ (("VOF", false), ("mixture", true)), (gravity, closed) ∈ (([0.0, -9.81, 0.0], false), ([3.0, -9.81, 0.0], true))
        mesh = test_mesh_2d(8, 8; lengths=(0.1, 0.1))
        function solution(x0)
            model, config, kw = multiphase(TB; iterations=5, periodic=true, mesh, mixture, gravity, closed,
                algorithm=closed ? (pref=0.0,) : (;), alpha=(x, y, z) -> x0 < x < x0 + 0.05 && y < 0.06 ? 1.0 : 0.0)
            sim = cd(() -> run!(Simulation(model, config; kw...)), mktempdir())
            host_cells(TB, model.domain, sim[:U]), host_cells(TB, model.domain, sim[:alpha])
        end
        key(c) = round.(Int, (mod(c[1], 0.1), c[2])./0.00625)
        cell = Dict(key(c.centre) => i for (i, c) ∈ enumerate(mesh.cells))
        shifted = [cell[key(c.centre - SVector(0.025, 0.0, 0.0))] for c ∈ mesh.cells]
        (Useam, aseam), (Umid, amid) = solution(0.0), solution(0.025)
        @test maxdiff(Umid, Useam[shifted]) < 1e-11*scale(Umid)
        @test maxdiff(amid, aseam[shifted]) < 1e-12
    end
end

# NEW SECTION: shared gradients
@testset "shared gradients" begin
    # SST reads raw ∇k, ∇ω for cross-diffusion and limited ones for convection
    TB.name === :cpu && @testset "SST convection reads limited k and ω gradients, diffusion the raw ones" begin
        model, config, kw = incompressible(TB; iterations=3, turbulence=KOmegaSST(), variant=true)
        sim = bound((model, config, kw))
        @test all((:k, :omega)) do n
            g, raw = solved(sim, n).gradients
            raw === XCALibre.Maths.gradient(sim.region, sim[n]; limited=false) && g !== raw && g.raw === raw
        end
    end

    # momentum.Uf holds the face velocity of the step's final U: the solver refreshes ∇U after the velocity correction
    @testset "Uf of the step's velocity: $name" for (name, case, kw0) ∈
            on_device((("PISO", incompressible, (transient=true,)), ("VOF", multiphase, (;))), 1)
        model, config, kw = case(TB; iterations=2, kw0...)
        sim = cd(() -> run!(Simulation(model, config; kw...)), mktempdir())
        fresh = Grad(sim[:U]; mesh=model.domain, bcs=sim.region.numerics.boundaries.U)
        grad!(fresh)
        same = TB.name === :cpu ? (==) : (≈) # a GPU rounds a product and a sum once where they meet in one kernel
        @test all(c -> same(Array(getfield(fresh.buffer, c).values), Array(getfield(sim[:Uf], c).values)), (:x, :y, :z))
    end
end

# NEW SECTION: steady state independent of Δt (face flux with the weighted old-time correction)
# lid-driven cavity steady by t = 4 at Δt 100 times apart
const CAV = test_mesh_2d(16, 16)
const CAV_ZONE = add_cellgroup!(test_mesh_2d(16, 16), :zone, Circle([0.5, 0.5], 0.25))

function cavity(tb, dt, scheme, alg; tend=4.0, zone=false, ncorrectors=0, mesh=zone ? CAV_ZONE : CAV, velocity=Schemes())
    m = backend_mesh(tb, mesh)
    cpiso = alg === :cpiso
    sources = zone ? (U=(RotatingZone(:zone; omega=2, axis=(0, 0, 1), origin=(0.5, 0.5, 0)),),) : (;)
    model = Physics(flow=cpiso ? Compressible() : Incompressible(),
        material=cpiso ? IdealGas(cp=1005.0, gamma=1.4, nu=0.05, kappa=PrandtlNumber(0.7)) : Newtonian(nu=0.05),
        energy=cpiso ? SensibleEnthalpy(Tref=288.15) : Isothermal(), sources=sources, domain=m)
    w = [0.0, 0.0, 0.0]
    walls = (:left, :right, :bottom, :top)
    bcs = (U=[Wall(:left, w), Wall(:right, w), Wall(:bottom, w), Dirichlet(:top, [1.0, 0.0, 0.0])], p=[Wall(n) for n ∈ walls])
    solvers, schemes = (U=tight12(Bicgstab()), p=tight12(cpiso ? Bicgstab() : Cg())), (U=velocity, p=Schemes())
    initial = (U=w, p=cpiso ? 1e5 : 0.0)
    if cpiso
        bcs = (; bcs..., T=[Dirichlet(n, 300.0) for n ∈ walls])
        solvers, schemes = (; solvers..., T=tight12(Bicgstab())), (; schemes..., T=Schemes())
        initial = (; initial..., T=300.0, rho=1e5/(287.0*300.0))
    end
    config = Configuration(; algorithm=cpiso ? CPISO() : PISO(; pref=0.0, ncorrectors), solvers, schemes, boundaries=bcs,
        initial)
    sim = run!(Simulation(model, config; time=Transient(scheme; dt, iterations=round(Int, tend/dt)), output=nothing))
    p = gather_cells(tb, m, sim[:p].values)
    [SVector(u, p) for (u, p) ∈ zip(gather_cells(tb, m, sim[:U].x.values), cpiso ? p .- sum(p)/length(p) : p)]
end

# steady channel on sheared cells with an outlet that reads the flow direction and a symmetry plane, whose rows differ in the
# components of U
const COUPLED_CHANNEL = test_mesh_2d(12, 8; lengths=(1.5, 1.0), jitter=0.2)
function coupled_channel(tb, algorithm, relax)
    m = backend_mesh(tb, COUPLED_CHANNEL)
    model = Physics(flow=Incompressible(), material=Newtonian(nu=0.01), domain=m)
    solver(s, relax) = SolverSetup(; preconditioner=Jacobi(), solver=s, relax, rtol=0.1, atol=1e-14, itmax=500)
    config = Configuration(; algorithm, solvers=(U=solver(Bicgstab(), 0.8), p=solver(Cg(), relax)),
        schemes=(U=Schemes(divergence=LinearUpwind()), p=Schemes()), initial=(U=[1.0, 0.0, 0.0], p=0.0),
        boundaries=(U=[Dirichlet(:left, [1.0, 0.0, 0.0]), InletOutlet(:right, [0.0, 0.0, 0.0]), Wall(:bottom, [0.0, 0.0, 0.0]), Symmetry(:top)],
            p=[Zerogradient(:left), Dirichlet(:right, 3.0), Wall(:bottom), Symmetry(:top)]))
    sim = run!(Simulation(model, config; time=Steady(iterations=400, stop_when=Converged(1e-10)), output=nothing))
    @test sim.status === :converged
    (host_cells(tb, m, sim[:U]), host_cells(tb, m, sim[:p])), sim.clock.step
end

TB.name === :cpu && @testset "SIMPLEC: the steady solution of SIMPLE, $name" for (name, mesh, sides) ∈ (
        ("on a non-orthogonal mesh", test_mesh_2d(12, 12; skew=0.5), ()), ("one cell thick between Empty patches", test_mesh_3d(10, 10, 1), (Empty(:back), Empty(:front))))
    w, names = [0.0, 0.0, 0.0], (:left, :right, :bottom, :top)
    cavity(algorithm, p) = (s = run!(Simulation(Physics(flow=Incompressible(), material=Newtonian(nu=0.1), domain=mesh),
        Configuration(; algorithm, solvers=(U=tight(Bicgstab(), 0.9), p=tight(Cg(), p)), schemes=(U=Schemes(), p=Schemes()), initial=(U=w, p=100.0),
            boundaries=(U=[Wall(:left), Wall(:right), Wall(:bottom), Wall(:top, [1.0, 0.0, 0.0]), sides...], p=[Wall.(names)...; sides...]));
        time=Steady(iterations=2000, stop_when=Converged(1e-9)), output=nothing)); (s.status, host_cells(TB, s.region.domain, s[:U])))
    (status, U), (_, V) = cavity(SIMPLEC(pref=100.0), 1.0), cavity(SIMPLE(pref=100.0), 0.2)
    @test status === :converged
    @test maximum(norm, U .- V) < 1e-6
end

@testset "Coupled: the steady solution of SIMPLE in fewer passes" begin
    on_backend(tb -> first(coupled_channel(tb, Coupled(), 1.0)); rtol=1e-7)
    if TB.name === :cpu
        ((U, p), passes), ((Uˢ, pˢ), passesˢ) = coupled_channel(TB, Coupled(), 1.0), coupled_channel(TB, SIMPLE(), 0.2)
        @test maximum(norm, U .- Uˢ) < 1e-8 && maximum(abs, p .- pˢ) < 1e-8
        @test passes < passesˢ
        @test_throws "a `relax` of 1" coupled_channel(TB, Coupled(), 0.3)
    end
end

# the steps after the one that builds it renew the hierarchy once each, whatever the pressure solves in a step
is_distributed(TB) || @testset "PISO keeps the preconditioner of p within a step" begin
    model, config, kw = incompressible(TB; iterations=3, transient=true, p_preconditioner=AMG(), algorithm=PISO(ncorrectors=1))
    sim = run!(Simulation(model, config; kw...))
    p = only(e for e ∈ sim.region.equations if e.name === :p)
    @test p.method.seam.solver.refresh_count == 2
end

const CAV_ROWS = [(alg, s) for alg ∈ (:piso, :cpiso) for s ∈ (Euler(), BDF2(), GeneralizedAlpha(0.5), TRBDF2())
    if TB.name === :cpu ? alg === :piso || !(s isa Union{BDF2,TRBDF2}) : s isa Euler && (alg === :piso || TB.name === :cuda)]
@testset "$alg cavity steady state independent of Δt, $scheme" for (alg, scheme) ∈ CAV_ROWS
    coarse = on_backend(tb -> cavity(tb, 0.2, scheme, alg); rtol=alg === :piso ? 1e-8 : 1e-6)
    if TB.name === :cpu
        fine = cavity(TB, 0.002, scheme, alg)
        @test maximum(abs(a[1] - b[1]) for (a, b) ∈ zip(coarse, fine)) < 3.5e-3
        @test maximum(abs(a[2] - b[2]) for (a, b) ∈ zip(coarse, fine)) < 0.025
    end
end

# the old flux a face keeps is compared with that of the old cell values, both by the interpolation of the velocity
TB.name === :cpu && @testset "piso cavity of distorted triangles, SkewCorrected(): steady state independent of Δt" begin
    of(dt) = cavity(TB, dt, Euler(), :piso; tend=8.0, ncorrectors=2, mesh=test_mesh_2d(8, 8; jitter=0.2, cells=:tri), velocity=Schemes(gradient=LeastSquares(), interpolation=SkewCorrected()))
    @test maximum(norm(a - b, Inf) for (a, b) ∈ zip(of(0.1), of(0.02))) < 0.03
end

TB.name === :cpu && @testset "flux_memory: none for an LES model, full otherwise, or as asked" begin
    memory(case; kw...) = (r = bound(case(TB; iterations=1, kw...)).region; kept = only(m for (k, m) ∈ r.cache if k isa Tuple && k[1] === :elimination && k[2] === r.fields.U).old_flux; isnothing(kept) ? NoFluxMemory() : kept.memory)
    @test memory(les) isa NoFluxMemory && memory(les; flux_memory=FullFluxMemory()) isa FullFluxMemory
    @test memory(incompressible; transient=true) isa FullFluxMemory && memory(compressible) isa FullFluxMemory
    for (A, m) ∈ ((PISO, LimitedFluxMemory()), (Coupled, NoFluxMemory()), (CPISO, LimitedFluxMemory()))
        @test memory(A === CPISO ? compressible : incompressible; transient=true, algorithm=A(flux_memory=m)) === m
    end
    @test memory(multiphase) isa FullFluxMemory && memory(multiphase; algorithm=(flux_memory=NoFluxMemory(),)) isa NoFluxMemory
    correction(m, a, b) = XCALibre.Equations.flux_correction(m, 0.8, a, b)
    @test correction(FullFluxMemory(), 1.0, 3.0) == -1.6
    @test correction.(LimitedFluxMemory(), 1.0, [1.0, 0.75, 1.5, -1.0]) ≈ [0.0, 0.15, -0.2, 0.0]
    @test correction.(LimitedFluxMemory(), 0.0, [0.0, 1.0]) == [0.0, 0.0] # a face at rest
    @test_throws MethodError PISO(flux_memory=NoFluxMemory) # the type, not a value
end

# the old fluxes of the face correction are relative to the frame, its interpolated part absolute
TB.name === :cpu && @testset "piso cavity with a rotating zone: steady state independent of Δt" begin
    coarse, fine = (cavity(TB, dt, Euler(), :piso; zone=true) for dt ∈ (0.2, 0.02))
    @test maximum(abs(a[1] - b[1]) for (a, b) ∈ zip(coarse, fine)) < 3.5e-3
end

if TB.name === :cpu
    # cells shrink fivefold along the flow, Linear convection, Courant number 1.2 in the smallest cells where a_P < V/Δt:
    # the face's old flux carried in full grew the face/cell mismatch by ≈ 1.3 per step (max|Ux| 1.3e8 after 500 steps);
    # BDF2 at θ_f = 1 or min(1, Δt/(ρ_f·rD_f)) too (max|Ux| 1e7, 2e6 after 500 steps)
    @testset "Δt-consistent face flux stable on a graded mesh, $scheme" for scheme ∈ (Euler(), BDF2())
        mesh = FOAM3D_mesh(pkgdir(XCALibre, "test/grids/OF_graded_channel/polyMesh"), scale=1)
        model = Physics(flow=Incompressible(), material=Newtonian(nu=1e-5), domain=mesh)
        bcs = (U=[Dirichlet(:inlet, [1.0, 0.0, 0.0]), Zerogradient(:outlet), Wall(:wall, [0.0, 0.0, 0.0]), Zerogradient(:top),
                Empty(:frontAndBack)],
            p=[Zerogradient(:inlet), Dirichlet(:outlet, 0.0), Wall(:wall), Dirichlet(:top, 0.0), Empty(:frontAndBack)])
        s(solver) = SolverSetup(solver=solver, preconditioner=Jacobi(), atol=1e-10)
        config = Configuration(solvers=(U=s(Bicgstab()), p=s(Cg())), schemes=(U=Schemes(divergence=Linear()), p=Schemes()), boundaries=bcs, initial=(U=[1.0, 0.0, 0.0], p=0.0))
        sim = run!(Simulation(model, config; time=Transient(scheme; dt=0.003, iterations=500), output=nothing))
        @test maximum(abs, sim[:U].x.values) < 1.1
        @test maximum(abs, sim[:U].y.values) < 1e-2
    end

    # NEW SECTION: non-orthogonal correctors
    # the converged face mass flux balances to round-off, not to the pressure rtol times the non-orthogonal source (an
    # uncorrected first pressure solve left that: 3e-6 to 4e-6 at rtol 1e-2); ncorrectors=2 runs the first corrector too
    @testset "non-orthogonal correctors: SIMPLE flux balance with a loose pressure solve" begin
        model, config, kw = incompressible(TB; iterations=100, algorithm=SIMPLE(ncorrectors=2))
        loose = SolverSetup(solver=Cg(), preconditioner=Jacobi(), relax=config.solvers.p.relax,
            rtol=1e-2, atol=1e-20, itmax=2000)
        config = Accessors.@set config.solvers = (; config.solvers..., p=loose)
        sim = Simulation(model, config; kw...)
        run!(sim)
        @test imbalance(model.domain, flux_of(sim).values) < 1e-8
    end
end

# NEW SECTION: a standalone PDE on ModelLoop (no flow, no material)
struct DiffusionDecay{T} <: AbstractModel
    D::T
    k::T
end
XCALibre.ModelFramework.fields(::DiffusionDecay) = (phi=FieldSpec(ScalarField),)
@maths XCALibre.ModelFramework.update!((; phi, D, k)::DiffusionDecay) = solve!(Time(phi) - Laplacian(D, phi) + Si(k, phi) == 0)

@testset "steady diffusion with decay on ModelLoop against cosh(m(L-x))/cosh(mL)" begin
    host = test_mesh_2d(40, 1; lengths=(1.0, 0.1))
    mesh = backend_mesh(TB, host)
    model = Physics(domain=mesh, models=(DiffusionDecay(1.0, 100.0),))
    bcs = (phi=[Dirichlet(:left, 1.0), Zerogradient(:right), Zerogradient(:bottom), Zerogradient(:top)],)
    config = Configuration(solvers=(phi=tight12(Cg()),), schemes=(phi=Schemes(),), boundaries=bcs)
    sim = cd(() -> run!(Simulation(model, config; time=Steady(iterations=2, stop_when=nothing), output=nothing)), mktempdir())
    @test sim.algorithm.params isa ModelLoop
    x = [c.centre[1] for c ∈ host.cells]
    φ = gather_cells(TB, mesh, sim[:phi])
    @test maximum(abs, φ .- cosh.(10 .* (1 .- x)) ./ cosh(10)) < 2e-2
end

# a Gaussian of width² 4D t0 at x0 spreads and decays: φ = √(t0/(t0 + t)) exp(-(x - x0)²/(4D(t0 + t)) - kt)
@testset "transient diffusion with decay on ModelLoop against a spreading Gaussian" begin
    host = test_mesh_2d(100, 1; lengths=(1.0, 0.01))
    mesh = backend_mesh(TB, host)
    D, k, t0, t, x0 = 1.0, 10.0, 2e-3, 2e-3, 0.5
    gauss(x, τ) = sqrt(t0/(t0 + τ))*exp(-(x - x0)^2/(4D*(t0 + τ)) - k*τ)
    model = Physics(domain=mesh, models=(DiffusionDecay(D, k),))
    bcs = (phi=[Zerogradient(s) for s ∈ (:left, :right, :bottom, :top)],)
    config = Configuration(solvers=(phi=tight12(Cg()),), schemes=(phi=Schemes(),), boundaries=bcs)
    sim = Simulation(model, config; time=Transient(dt=t/20, iterations=20), output=nothing)
    copyto!(sim[:phi].values, [gauss(c[1], 0.0) for c ∈ Array(mesh.cell_centre)])
    cd(() -> run!(sim), mktempdir())
    @test sim.clock.time ≈ t
    φ = gather_cells(TB, mesh, sim[:phi])
    @test maximum(abs, φ .- [gauss(c.centre[1], t) for c ∈ host.cells]) < 1e-2
end

# phi is the source of its own diffusion equation, one pass behind on purpose or not
struct Follower <: AbstractModel
    meant::Bool
end
Follower() = Follower(false)
XCALibre.ModelFramework.fields(::Follower) = (psi=FieldSpec(ScalarField),)
XCALibre.ModelFramework.lagged(f::Follower) = f.meant ? (:phi,) : ()
@maths XCALibre.ModelFramework.update!((; psi, phi)::Follower) = solve!(Time(psi) - Laplacian(1.0, psi) == phi)
# a source of what a field reads: phi, which a scoped field reads under its scope
struct Feed <: AbstractSource end
@maths XCALibre.ModelFramework.source((; phi)::Feed) = phi
struct Counter <: AbstractModel end
XCALibre.ModelFramework.fields(::Counter) = (count=FieldSpec(ScalarField; solved=false),)
XCALibre.ModelFramework.update!(m::Bound{Counter}) = (m.count.values .+= 1; nothing)
struct Capped <: AbstractModel
    dt::Float64
end
# adds the number of its updates to phi: state outside the fields, which a restart must carry
struct Ramp <: AbstractModel end
# holds the count of the Ramp on a patch: a condition reads a named value of a model by name
struct RampCount{P} <: AbstractBoundary
    patch::P
end
@maths XCALibre.boundary_law((; n)::RampCount) = Value(n)
XCALibre.ModelFramework.fields(::Ramp) = (phi=FieldSpec(ScalarField; solved=false), n=ScalarSpec())
@maths function XCALibre.ModelFramework.update!((; phi, n)::Ramp)
    n .+= 1
    phi .+= n
end
XCALibre.ModelFramework.update!(::Bound{Capped}) = nothing
XCALibre.ModelFramework.max_dt(m::Bound{Capped}) = m.params.dt

if TB.name === :cpu
    @testset "update order: lag warning, lagged, describe, Every" begin
        mesh = test_mesh_2d(4, 1)
        bc(n) = [Dirichlet(:left, 1.0), Zerogradient(:right), Zerogradient(:bottom), Zerogradient(:top)]
        case(models) = (Physics(; domain=mesh, models), Configuration(solvers=(phi=tight12(Cg()), psi=tight12(Cg())),
            schemes=(phi=Schemes(), psi=Schemes()), boundaries=(phi=bc(:phi), psi=bc(:psi))))
        sim6(model, config; time=Steady(iterations=6, stop_when=Converged(1e-12))) = Simulation(model, config; time, output=nothing)
        wrong = case((Follower(), DiffusionDecay(1.0, 1.0), Every(3, Counter())))
        sim = @test_logs (:warn, r"Follower reads `phi`, which DiffusionDecay solves later") match_mode=:any sim6(wrong...)
        @test only(describe(sim).update_order[1].reads).pass == "previous pass"
        @test describe(sim).update_order[2].model == "DiffusionDecay"
        cd(() -> run!(sim), mktempdir())
        @test sim.clock.step ≥ 3 && all(==(sim.clock.step ÷ 3), sim.region.models.models[3].count.values)
        sim = @test_logs min_level=Base.CoreLogging.Warn sim6(case((Follower(true), DiffusionDecay(1.0, 1.0)))...)
        @test only(describe(sim).update_order[1].reads).pass == "previous pass"
        sim = @test_logs min_level=Base.CoreLogging.Warn sim6(case((DiffusionDecay(1.0, 1.0), Follower()))...)
        @test only(describe(sim).update_order[2].reads).pass == "this pass"
        model, config = case((DiffusionDecay(1.0, 1.0), Every(2, Follower())))
        @test_throws r"Every\(2, Follower\): its equations have a time derivative" sim6(model, config; time=Transient(dt=1.0, iterations=6))
    end

    @testset "At moves a model to a slot; Scoped renames what it owns and the reads it is given" begin
        mesh = test_mesh_2d(4, 1)
        bc = [Dirichlet(:left, 1.0), Zerogradient(:right), Zerogradient(:bottom), Zerogradient(:top)]
        per(names, v) = NamedTuple{names}(map(_ -> v, names))
        case(models, names; sources=(;)) = (Physics(; domain=mesh, models, sources),
            Configuration(solvers=per(names, tight12(Cg())), schemes=per(names, Schemes()), boundaries=per(names, bc)))
        sim3(model, config) = Simulation(model, config; time=Steady(iterations=3, stop_when=nothing), output=nothing)
        run(models, names; kw...) = cd(() -> run!(sim3(case(models, names; kw...)...)), mktempdir())
        plain = run((DiffusionDecay(1.0, 1.0), Follower()), (:phi, :psi); sources=(psi=(Feed(),),))
        follower = Scoped(:a, Follower(); reads=(:phi,))
        scoped = run((Scoped(:a, DiffusionDecay(1.0, 1.0)), follower), (:phi_a, :psi_a); sources=(psi_a=(Feed(),),))
        @test plain.region.fields[:psi].values == scoped.region.fields[:psi_a].values # Feed of psi_a reads phi_a
        @test map(n -> XCALibre.ModelFramework.scoped_name(follower, n), (:psi, :phi, :nu)) == (:psi_a, :phi_a, :nu)
        @test XCALibre.ModelFramework.scoped_name(At(BeforeFlow(), follower), :phi) === :phi_a
        fed(equation) = XCALibre.ModelFramework._scoped_source(follower, equation, Feed()) # reads phi
        @test fed(:psi) === Feed()
        @test_throws "give a formula" fed(:T)
        nested = run((Scoped(:b, Scoped(:a, DiffusionDecay(1.0, 1.0))),), (:phi_a_b,))
        @test plain.region.fields[:phi].values == nested.region.fields[:phi_a_b].values
        sim = sim3(case((At(BeforeFlow(), Counter()),), ())...)
        @test describe(sim).update_order[1].slot == "BeforeFlow"
        model, config, kw = incompressible(TB; iterations=1, models=(At(AfterPhase(), Counter()),))
        @test_throws r"SIMPLE does not have.*BeforeFlow\(\), AfterCorrection\(\), AfterFlow\(\)" Simulation(model, config; kw...)
    end

    @testset "test_model: a model's state outside its fields is restored after it is bound again (G1)" begin
        test_model(Ramp())
    end

    @testset "a boundary condition reads the named value of a model" begin
        sides = [RampCount(:left), Zerogradient(:right), Zerogradient(:bottom), Zerogradient(:top)]
        sim = Simulation(Physics(; domain=test_mesh_2d(4, 1), models=(Ramp(), Scoped(:c, DiffusionDecay(1.0, 0.0)))),
            Configuration(solvers=(phi_c=tight12(Cg()),), schemes=(phi_c=Schemes(),), boundaries=(phi_c=sides,)); time=Steady(iterations=3, stop_when=nothing), output=nothing)
        @test all(≈(3.0), run!(sim)[:phi_c].values)
        rebind!(sim, sim.region.domain) # the condition and the model bound again share one value
        @test all(≈(6.0), run!(sim; iterations=3)[:phi_c].values)
    end

    @testset "a model's max_dt limits the step of a transient algorithm" begin
        model, config, kw = incompressible(TB; iterations=2, transient=true, dt=2e-4, models=(Capped(5e-5),))
        sim = cd(() -> run!(Simulation(model, config; kw...)), mktempdir())
        @test sim.clock.dt == 5e-5 && sim.clock.time ≈ 1e-4
    end

    @testset "Physics bind checks name the valid choices" begin
        refusal(f) = try f(); "" catch e; e isa ArgumentError ? e.msg : "" end
        mesh = test_mesh_2d(4, 1)
        model, config, kw = incompressible(TB; iterations=1)
        @test occursin("use Coupled() or SIMPLE() or SIMPLEC()", refusal(() -> Simulation(model, Accessors.@set(config.algorithm = CSIMPLE()); kw...)))
        bind(; k...) = refusal(() -> Simulation(Physics(; domain=mesh, k...), config; kw...))
        air = IdealGas(cp=1005.0, gamma=1.4, nu=1e-5, kappa=PrandtlNumber(0.7))
        @test occursin("needs a solved flow", bind(turbulence=KOmega()))
        @test occursin("SensibleEnthalpy()", bind(flow=WeaklyCompressible(), material=air))
        @test occursin("ConductingSolid", bind(energy=Conduction()))
        @test occursin("use Godunov()", bind(flow=Compressible(), material=air, energy=TotalEnergy()))
        two = (material=TwoPhaseMixture(tracked=:a, sigma=0.07, a=Newtonian(mu=1e-3, rho=1000.0), b=Newtonian(mu=1e-5, rho=1.0)),)
        @test occursin("holds no surface", bind(; two..., flow=DriftFlux(gravity=(0, -9.81, 0))))
        m, c, kw = multiphase(TB; iterations=1, mixture=true)
        @test occursin("use DriftFluxPISO()", refusal(() -> Simulation(m, Accessors.@set(c.algorithm = VOFPISO()); kw...)))
        m, c, kw = godunov(TB; iterations=1, energy=InternalEnergy(Tref=0.0))
        @test occursin("energy = TotalEnergy()", refusal(() -> Simulation(m, c; kw...)))
    end

    # the cell names give the solver each case runs: the parts propose it, or the case names it
    @testset "every fingerprint case runs the algorithm its name gives" begin
        today = ("csimplec" => CSIMPLEC, "csimple" => CSIMPLE, "cpiso" => CPISO, "simplec" => SIMPLEC, "simple" => SIMPLE,
            "piso" => PISO, "coupled" => Coupled, "les" => PISO, "heat" => HeatConduction, "mrf" => SIMPLE, "godunov" => Godunov,
            "film" => FilmPISO, "vof" => VOFPISO, "mixture" => DriftFluxPISO)
        for (name, c) ∈ CELLS
            model, config, kw = c.case(TB; iterations=1, c.kw...)
            algorithm = something(config.algorithm, XCALibre.Driver.default_algorithm(model, kw.time))
            @test (name => nameof(typeof(algorithm))) ==
                (name => nameof(last(first(filter(p -> startswith(name, first(p)), today)))))
        end
    end
end

# NEW SECTION: sources of continuity and of the volume fraction
@testset "continuity source: ∇·U = S after a SIMPLE iteration" begin
    S(x, t) = x[1] < 0.5 ? 0.3 : -0.3 # a closed box: no net volume
    mesh = test_mesh_2d(8, 8)
    model, config, kw = cavity_case(; mesh=backend_mesh(TB, mesh), iterations=1)
    config = Configuration(; algorithm=SIMPLE(), config.schemes, config.boundaries,
        solvers=(U=config.solvers.U, p=tight12(Cg())))
    model = Physics(model.flow, model.material, model.turbulence, model.energy, (continuity=(S,),),
        model.models, model.domain)
    sim = run!(Simulation(model, config; kw...))
    d = ScalarField(model.domain)
    div!(d, sim[:phif], model.domain)
    @test maximum(abs, host_cells(TB, model.domain, d) .- [S(x, 0.0) for x ∈ mesh.cells.centre]) < 1e-10
end

struct Generation <: AbstractSource end
@maths XCALibre.ModelFramework.source(::Generation) = (2.0, -5.0)
is_distributed(TB) || @testset "alpha source: Su + Sp α, implicit in Sp; continuity goes to p_rgh" begin
    model, config, kw = multiphase(TB; iterations=1, gravity=[0.0, 0.0, 0.0], sigma=0.0, alpha=(x, y, z) -> 0.4)
    model = Physics(model.flow, model.material, model.turbulence, model.energy,
        (alpha=(Generation(),), continuity=((x, t) -> 0.0,)), model.models, model.domain)
    sim = run!(Simulation(model, config; kw...))
    @test maximum(abs, Array(sim[:alpha].values) .- (0.4 + 1e-4*2.0)/(1 + 1e-4*5.0)) < 1e-15
    p_rgh = only(filter(e -> e.name === :p_rgh, sim.region.equations))
    @test any(s -> s isa XCALibre.Discretise.PointSource, p_rgh.eqn.model.sources)
end

# NEW SECTION: rotating zones
# a zone in the channel's middle: Coriolis on its cells, fluxes of its faces relative to the frame in every algorithm
# (PISO and CSIMPLE share the flux paths of SIMPLE and CPISO, which runs the pressure-convection flux)
function zone_case(case; kw...)
    mesh = add_cellgroup!(channel_mesh(), :fan, Circle([0.03, 0.01], 0.008))
    m, c, k = case(TB; iterations=1, mesh, kw...)
    zone = RotatingZone(:fan; omega=50, axis=(0, 0, 1), origin=(0.03, 0.01, 0))
    Physics(m.flow, m.material, m.turbulence, m.energy, (U=(zone,),), m.models, m.domain), c, k, mesh
end

is_distributed(TB) || @testset "rotating zone: face fluxes relative to the frame from start-up ($name)" for (name, case, kw) ∈ (
        ("SIMPLE", incompressible, (;)), ("CPISO", compressible, (flow=Compressible(),)))
    model, config, kw, mesh = zone_case(case; kw...) # mesh: the host one
    sim = Simulation(model, config; kw...)
    cd(() -> XCALibre.Driver.start_run!(sim), mktempdir())
    frame = Array(XCALibre.Simulate.frame_flux(sim.region).values)
    zone = mesh.cell_group .== 1
    touches = [zone[o[1]] || zone[o[2]] for o ∈ mesh.face_ownerCells]
    Ω, x0 = SVector(0, 0, 50.0), SVector(0.03, 0.01, 0)
    @test count(touches) > 0 && frame ≈ touches .* [(Ω × (c - x0)) ⋅ (a*n) for (c, a, n) ∈
        zip(mesh.face_centre, mesh.face_area, mesh.face_normal)]
    ρf = XCALibre.ModelPhysics.compressible(model.flow) ? Array(sim[:rhof].values) : 1.0
    Uf = sim[:Uf]
    UfS = [SVector(u...) ⋅ (a*n) for (u, a, n) ∈ zip(zip(Array.((Uf.x.values, Uf.y.values, Uf.z.values))...), mesh.face_area, mesh.face_normal)]
    @test Array(flux_of(sim).values) ≈ ρf .* (UfS .- frame)
    @test all(isfinite, cd(() -> run!(Simulation(model, config; kw...)), mktempdir())[:U].x.values)
end

is_distributed(TB) || @testset "rotating zone: refused by Godunov and VOFPISO; rothalpy work on the enthalpy only" begin
    m, c, k = godunov(TB; iterations=1)
    zone = RotatingZone(:fan; omega=50, axis=(0, 0, 1), origin=(0.03, 0.01, 0))
    mesh = backend_mesh(TB, add_cellgroup!(channel_mesh(), :fan, Circle([0.03, 0.01], 0.008)))
    model = Physics(m.flow, m.material, m.turbulence, m.energy, (U=(zone,),), m.models, mesh)
    @test_throws "relative to its frame" Simulation(model, c; k...)
    m, c, k = multiphase(TB; iterations=1, mesh=add_cellgroup!(test_mesh_2d(8, 8; lengths=(0.1, 0.1)), :fan, Circle([0.05, 0.05], 0.02)))
    zone = RotatingZone(:fan; omega=5, axis=(0, 0, 1), origin=(0.05, 0.05, 0))
    model = Physics(m.flow, m.material, m.turbulence, m.energy, (U=(zone,),), m.models, m.domain)
    @test_throws "takes no rotating zone" Simulation(model, c; k...)
    h, e = (first(zone_case(compressible; flow=Compressible(), energy)) for energy ∈ (SensibleEnthalpy, InternalEnergy))
    @test length(XCALibre.Simulate.implied_sources(zone, h, :T)) == 1 && isempty(XCALibre.Simulate.implied_sources(zone, e, :T))
end

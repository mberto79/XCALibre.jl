# Heat transfer of flows: buoyancy (a fluid at rest on any mesh, the hydrostatic pressure of a gas, the heated cavity), the energy
# of an incompressible flow and its walls. On cuda and mpi one row per kernel family.
include(joinpath(@__DIR__, "common.jl"))
import XCALibre.Simulate as SI

const SIDES = (:left, :right, :bottom, :top)
values_of(sim, name) = host_cells(TB, sim.region.domain, sim[name])
settings(solver; relax=1.0, rtol=1e-12, atol=1e-13) = SolverSetup(; solver, preconditioner=Jacobi(), relax, rtol, atol, itmax=2000)
solvers(; U=1.0, p=1.0, T=1.0, solver=Cg(), kw...) = (U=settings(Bicgstab(); relax=U, kw...), p=settings(solver; relax=p, kw...), T=settings(Bicgstab(); relax=T, kw...))
errmsg(f) = try (f(); "") catch e sprint(showerror, e) end

# NEW SECTION: buoyancy

# T = y, hot above, and the pressure that carries the weight: ∂p/∂y = (0.3 - y) g, y the distance along `up`
function stratified(mesh, algorithm; open=false, up=SVector(0.0, 1.0, 0.0), time=Transient(dt=0.01, iterations=10))
    walls = filter(n -> !(open && n === :top), SIDES)
    weight(y) = -100*(0.3y - y^2/2)
    Simulation(Physics(flow=Incompressible(gravity=Tuple(-100up)), material=Newtonian(nu=1e-2, cp=1.0, kappa=1e-12, beta=1.0),
        energy=SensibleEnthalpy(Tref=0.3), domain=backend_mesh(TB, mesh)), Configuration(; algorithm, solvers=solvers(),
        schemes=(U=Schemes(), p=Schemes(), T=Schemes()), initial=(U=[0.0, 0.0, 0.0], p=x -> weight(x ⋅ up) - open*weight(1.0), T=x -> x ⋅ up),
        boundaries=(U=[Wall.(walls)...; (open ? [Zerogradient(:top)] : [])...], p=[Wall.(walls)...; (open ? [Dirichlet(:top, 0.0)] : [])...],
            T=[Zerogradient.((:left, :right, :bottom))...; open ? Dirichlet(:top, 1.0) : Zerogradient(:top)])); time, output=nothing)
end
@testset "a stratified fluid stays at rest on a distorted mesh: $(nameof(typeof(algorithm))), $name" for (algorithm, name, mesh, kw) ∈ on_device((
        (PISO(pref=0.0), "jittered and skewed", test_mesh_2d(8, 8; jitter=0.2, skew=0.2), (;)),
        (PISO(ncorrectors=1), "open above", test_mesh_2d(8, 8; jitter=0.2, skew=0.2), (; open=true)),
        (PISO(pref=0.0, ncorrectors=1), "gravity across the walls", test_mesh_2d(8, 8; jitter=0.2, skew=0.4), (; up=SVector(1.0, 1.0, 0.0)/sqrt(2))),
        (Coupled(pref=0.0, rtol=1e-10), "triangles", test_mesh_2d(8, 8; cells=:tri), (;))), 1)
    up = get(kw, :up, SVector(0.0, 1.0, 0.0))
    sim = run!(stratified(mesh, algorithm; kw...))
    @test maximum(norm, values_of(sim, :U)) < 1e-10
    @test values_of(sim, :T) ≈ [c ⋅ up for c ∈ mesh.cells.centre]
end

# an isothermal gas column under gravity: at rest, p = p₀ exp(g(H - y)/RT)
@testset "the hydrostatic pressure of a gas, $(nameof(typeof(algorithm)))" for (algorithm, flow, time, relax) ∈ on_device((
        (CSIMPLEC(), Compressible, Steady(iterations=150), (U=0.7,)), (CSIMPLE(), WeaklyCompressible, Steady(iterations=300), (U=0.7, p=0.3)),
        (CPISO(), Compressible, Transient(dt=1.0, iterations=20), (;))), 1)
    H, g, RT = 1000.0, 9.81, 287.0*300
    mesh = test_mesh_2d(4, 20; lengths=(100.0, H))
    walls = (:left, :right, :bottom)
    p(x) = 1e5*exp(g*(H - x[2])/RT)
    sim = run!(Simulation(Physics(flow=flow(gravity=(0, -g, 0)), material=IdealGas(cp=1004.5, R=287.0, mu=10.0), energy=SensibleEnthalpy(Tref=300.0),
        domain=backend_mesh(TB, mesh)), Configuration(; algorithm, solvers=solvers(; relax..., rtol=1e-6), schemes=(U=Schemes(), p=Schemes(), T=Schemes()),
        initial=(U=[0.0, 0.0, 0.0], p=time isa Steady ? 1e5 : p, T=300.0), boundaries=(U=[Wall.(walls)...; Zerogradient(:top)], p=[Wall.(walls)...; Dirichlet(:top, 1e5)],
            T=[Dirichlet(n, 300.0) for n ∈ SIDES])); time, output=nothing))
    @test values_of(sim, :p) ≈ p.(mesh.cells.centre) rtol=1e-5
    @test maximum(norm, values_of(sim, :U)) < 1e-3
end

# the density-based algorithm: its weight is balanced on the faces, to second order with any flux and reconstruction
box_of_gas(mesh; algorithm, time, p, T, T_walls=(;), gravity=nothing, solvers=(;), material...) = run!(Simulation(Physics(flow=Compressible(; gravity),
        material=IdealGas(; material...), energy=TotalEnergy(), domain=backend_mesh(TB, mesh)), Configuration(; algorithm, solvers, schemes=(default=Schemes(),), initial=(; U=[0.0, 0.0, 0.0], p, T),
    boundaries=(U=[Wall.(SIDES)...], p=[Zerogradient.(SIDES)...], T=[haskey(T_walls, n) ? Dirichlet(n, T_walls[n]) : Zerogradient(n) for n ∈ SIDES])); time, output=nothing))
@testset "an isothermal gas under gravity stays at rest: Godunov, $(nameof(typeof(flux))), $(nameof(typeof(reconstruction)))" for (flux, reconstruction) ∈
        on_device(((HLLC(), MUSCL(VanLeer())), (Rusanov(), Upwind())), 1)
    H, g = 1000.0, 9.81
    function peak(n) # of the speed over 5 s, 49 m/s in free fall
        sim = box_of_gas(test_mesh_2d(4, n; lengths=(400.0, H)); algorithm=Godunov(; flux, reconstruction), gravity=(0, -g, 0), cp=1004.5, R=287.0, mu=1e-5,
            time=Transient(RK2(); dt=0.02, iterations=5), p=x -> 1e5*exp(g*(H - x[2])/(287.0*300)), T=300.0)
        maximum(k -> maximum(norm, values_of(run!(sim; iterations=5), :U)), 1:49)
    end
    u = peak(20)
    @test u < 1e-4
    TB.name === :cpu && @test u/peak(40) > 3.5
end

# ∫κ dT, κ = μcₚ/Pr, is linear between the plates, at the uniform pressure of a gas at rest
TB.name === :cpu && @testset "a gas between two plates, density-based: laws of its conductivity and heat capacity" begin
    mesh, cp, mu = test_mesh_2d(1, 16; lengths=(0.01, 0.01)), Polynomial(:T, (900.0, 0.2)), Sutherland(mu_ref=1.716e-3, T_ref=273.15, S=110.4)
    sim = box_of_gas(mesh; algorithm=Godunov(flux=HLLC()), T_walls=(bottom=300.0, top=600.0), cp, mu, R=287.0, solvers=(W=settings(Bicgstab(); rtol=1e-8),),
        time=Transient(Euler(); dt=0.02, iterations=60, outer_loops=3), p=1e5, T=450.0)
    Ts = range(300.0, 600.0; length=3001)
    Θ = cumsum([T^1.5/(T + 110.4)*(900 + 0.2T) for T ∈ Ts])
    @test values_of(sim, :T) ≈ [Ts[findfirst(>=(Θ[1] + c[2]/0.01*(Θ[end] - Θ[1])), Θ)] for c ∈ mesh.cells.centre] rtol=2e-3
    p = values_of(sim, :p)
    @test maximum(p) - minimum(p) < 1e-3*maximum(p)
end

# h + K + gy is that of the inlet all the way up
TB.name === :cpu && @testset "a gas that rises cools by g/cₚ" begin
    mesh, g = test_mesh_2d(2, 20; lengths=(100.0, 1000.0)), 9.81
    sim = run!(Simulation(Physics(flow=Compressible(gravity=(0, -g, 0)), material=IdealGas(cp=1004.5, R=287.0, mu=1e-5), energy=SensibleEnthalpy(Tref=300.0), domain=mesh),
        Configuration(; algorithm=CSIMPLEC(), solvers=solvers(; U=0.7, p=0.7, T=0.9, rtol=1e-6), schemes=(U=Schemes(), p=Schemes(), T=Schemes(divergence=Upwind())),
        initial=(U=[0.0, 20.0, 0.0], p=x -> 1e5*exp(g*(1000 - x[2])/(287*300)), T=300.0), boundaries=(U=[Slip(:left), Slip(:right), Dirichlet(:bottom, [0.0, 20.0, 0.0]), Zerogradient(:top)],
            p=[Slip(:left), Slip(:right), Zerogradient(:bottom), Dirichlet(:top, 1e5)], T=[Slip(:left), Slip(:right), Dirichlet(:bottom, 300.0), Zerogradient(:top)]));
        time=Steady(iterations=300), output=nothing))
    total = [T + norm(u)^2/(2*1004.5) + g*c[2]/1004.5 for (T, u, c) ∈ zip(values_of(sim, :T), values_of(sim, :U), mesh.cells.centre)]
    @test total ≈ fill(300 + 400/(2*1004.5) - g*25/1004.5, 40) rtol=1e-5 # upwind: half a cell behind the inlet
end

# de Vahl Davis: Ra = 10⁴, Pr = 0.71, Nu = 2.2448
function heated_cavity(n; Ra=1e4, Pr=0.71, algorithm=SIMPLEC(pref=0.0), relax=(U=0.8, T=0.9), time=Steady(iterations=1500, stop_when=Converged(1e-10)))
    linear = Schemes(divergence=Linear())
    run!(Simulation(Physics(flow=Incompressible(gravity=(0, -Ra*Pr, 0)), material=Newtonian(nu=Pr, cp=1.0, kappa=1.0, beta=1.0),
        energy=SensibleEnthalpy(Tref=0.5), domain=backend_mesh(TB, test_mesh_2d(n, n))), Configuration(; algorithm,
        solvers=solvers(; relax..., rtol=1e-2), schemes=(U=linear, p=Schemes(), T=linear), initial=(U=[0.0, 0.0, 0.0], p=0.0, T=0.5),
        boundaries=(U=[Wall(n) for n ∈ SIDES], p=[Wall(n) for n ∈ SIDES], T=[Dirichlet(:left, 1.0), Dirichlet(:right, 0.0), Zerogradient(:bottom), Zerogradient(:top)]));
        time, output=nothing))
end
function nusselt(sim, n)
    T, x = values_of(sim, :T), [c[1] for c ∈ test_mesh_2d(n, n).cells.centre]
    [sum(2(1 - T[i]) for i ∈ eachindex(T) if x[i] < 1/n), sum(2T[i] for i ∈ eachindex(T) if x[i] > 1 - 1/n)]
end
@testset "the heated cavity: its Nusselt number, second order; what enters leaves" begin
    if TB.name === :cpu
        Nu = [nusselt(heated_cavity(n), n) for n ∈ (16, 32)]
        @test all(n -> isapprox(n...; rtol=1e-6), Nu)
        @test (4Nu[2][1] - Nu[1][1])/3 ≈ 2.2448 rtol=2e-3
        @test nusselt(heated_cavity(16; algorithm=Coupled(pref=0.0), relax=(U=0.95, T=1.0)), 16) ≈ Nu[1] rtol=2e-4 # the face flux of a steady run depends on the relaxation
    else
        @test nusselt(heated_cavity(16), 16) ≈ [2.3201334, 2.3201334] rtol=1e-6
    end
end

# NEW SECTION: the energy of an incompressible flow

# a turbulent channel heated through its lower wall and by a source: what the water carries out is what went in
const WATER = (rho=1000.0, cp=4180.0, kappa=0.6)
function heated_channel(; wall=FixedHeatFlux(:bottom, 5e4), energy=SensibleEnthalpy(Tref=300.0), material=Newtonian(; nu=1e-6, WATER...), iterations=400)
    mesh = test_mesh_2d(12, 6; lengths=(0.3, 0.05))
    k, ω = 0.01, 100.0
    upwind = Schemes(divergence=Upwind())
    ends(φ) = [Dirichlet(:left, φ), Zerogradient(:right)]
    top(n) = Symmetry(n)
    Simulation(Physics(; flow=Incompressible(), material, energy, turbulence=KOmegaSST(), sources=(T=1e6,), domain=backend_mesh(TB, mesh)),
        Configuration(; schemes=(U=upwind, p=Schemes(), T=upwind, k=upwind, omega=upwind),
        solvers=(; solvers(; U=0.8, p=0.3, T=1.0, rtol=1e-6)..., k=settings(Bicgstab(); relax=0.8, rtol=1e-6), omega=settings(Bicgstab(); relax=0.8, rtol=1e-6)),
        initial=(U=[1.0, 0.0, 0.0], p=0.0, T=300.0, k, omega=ω, nut=k/ω),
        boundaries=(U=[ends([1.0, 0.0, 0.0])...; Wall(:bottom); top(:top)], p=[Zerogradient(:left), Dirichlet(:right, 0.0), Wall(:bottom), top(:top)],
            T=[ends(300.0)...; wall; top(:top)], k=[ends(k)...; KWallFunction(:bottom); top(:top)],
            omega=[ends(ω)...; OmegaWallFunction(:bottom); top(:top)], nut=[Extrapolated(:left), Extrapolated(:right), NutWallFunction(:bottom), top(:top)]));
        time=Steady(; iterations, stop_when=Converged(1e-10)), output=nothing)
end
@testset "the heat of an incompressible turbulent channel: its balance, κ + ρcₚα_t with the thermal log law at the wall" begin
    sim = run!(heated_channel())
    m = sim.region.domain
    T, x = values_of(sim, :T), [c for c ∈ test_mesh_2d(12, 6; lengths=(0.3, 0.05)).cells.centre]
    u = values_of(sim, :U)
    out = [i for i ∈ eachindex(x) if x[i][1] > 0.3 - 0.3/12]
    (; rho, cp) = WATER
    @test rho*cp*sum(i -> u[i][1]*(T[i] - 300)*0.05/6, out) ≈ 5e4*0.3 + 1e6*0.3*0.05 rtol=1e-3
    if !is_distributed(TB)
        faces = SI.patch_faces(sim.region, :bottom)
        host(n) = Array(sim[n].values)
        law, c = NutWallFunction(:bottom).value, Array(m.boundary_cellsID)[faces]
        yplus = law.cmu^0.25*(0.05/12)*sqrt.(host(:k)[c])/1e-6
        αt = XCALibre.ModelPhysics.alphat_wall.(Ref(law), yplus, 1e-6, 1e-6*rho*cp/0.6, 0.85)
        @test all(>(1e-6), αt)
        @test host(:kappaf)[faces] ≈ 0.6 .+ rho*cp*αt rtol=1e-10
        inner = length(m.boundary_cellsID)+1:length(host(:kappaf))
        @test host(:kappaf)[inner] ≈ 0.6 .+ rho*cp*host(:nutf)[inner]/0.85 rtol=1e-10
    end
end

TB.name === :cpu && @testset "an incompressible region joined to a solid: the resistances in series; what an energy needs" begin
    slab(origin; kw...) = (; domain=backend_mesh(TB, test_mesh_2d(10, 2; lengths=(0.1, 0.01), origin)), kw...)
    config(T; kw...) = Configuration(; schemes=(U=Schemes(), p=Schemes(), T=Schemes()), solvers=solvers(), boundaries=(; T=[Zerogradient(:bottom); Zerogradient(:top); T], kw...), initial=(; T=350.0))
    fluid = (Physics(; slab((0.0, 0.0))..., flow=Incompressible(), material=Newtonian(nu=1e-3, rho=2.0, cp=100.0, kappa=0.3), energy=SensibleEnthalpy(Tref=300.0)),
        config(Dirichlet(:left, 400.0); U=[Wall(n) for n ∈ SIDES], p=[Wall(n) for n ∈ SIDES]))
    solid = (Physics(; slab((0.1, 0.0))..., material=ConductingSolid(rho=1.0, cp=1.0, kappa=3.0), energy=Conduction()), (c = config(Dirichlet(:right, 300.0));
        Configuration(; schemes=(T=Schemes(),), solvers=(; c.solvers.T), c.boundaries, c.initial)))
    sim = run!(Simulation(; regions=(; fluid, solid), interfaces=(joint=Interface(:fluid => :right, :solid => :left; law=ConjugateHeat()),),
        time=Transient(dt=1e9, iterations=4), output=nothing))
    q = 100/(0.1/0.3 + 0.1/3)
    @test collect(sim.interfaces[1].fluxes.Q) ≈ [-0.01q, 0.01q] rtol=1e-6
    fails(; kw...) = errmsg(() -> heated_channel(; kw...))
    @test occursin("needs constant cp and kappa", fails(material=Newtonian(nu=1e-6)))
    @test occursin("takes `energy = SensibleEnthalpy", fails(energy=InternalEnergy(Tref=300.0)))
    @test occursin("give `material = Newtonian(...; beta)`", errmsg(() -> run!(Simulation(Physics(; slab((0.0, 0.0))..., flow=Incompressible(gravity=(0, -1, 0)), material=Newtonian(nu=1.0, cp=1.0, kappa=1.0),
        energy=SensibleEnthalpy(Tref=1.0)), last(fluid); time=Steady(iterations=1), output=nothing))))
end

# NEW SECTION: heat through the walls of a supersonic flow

# Mach 2 air over a plate cooled from below; `wall` replaces the plate by a condition of T
const MACH2 = 2*sqrt(1.4*287.143*300)
function supersonic(algorithm, energy; wall=nothing, skew=0.0, iterations=3000, time=Steady(; iterations, stop_when=Converged(1e-6)))
    upwind = Schemes(divergence=Upwind())
    sides(φ, others...) = [Dirichlet(:left, φ), Extrapolated(:right), others...]
    linear = algorithm isa Godunov ? (time isa Steady ? (;) : (W=settings(Bicgstab(); rtol=1e-3),)) : solvers(; U=0.5, p=0.3, T=0.5, rtol=1e-2, solver=Bicgstab())
    gas = (Physics(flow=Compressible(), material=IdealGas(cp=1005.0, gamma=1.4, nu=2e-2, kappa=PrandtlNumber(0.7)), energy=energy,
        domain=backend_mesh(TB, test_mesh_2d(24, 12; lengths=(0.06, 0.02), skew))), Configuration(; algorithm, solvers=linear, schemes=(U=upwind, p=upwind, T=upwind),
        initial=(U=[MACH2, 0, 0], p=1e5, T=300.0), boundaries=(U=sides([MACH2, 0, 0], Wall(:bottom), Symmetry(:top)), p=sides(1e5, Wall(:bottom), Symmetry(:top)),
            T=sides(300.0, Symmetry(:top), (isnothing(wall) ? () : (wall,))...))))
    plate = (Physics(material=ConductingSolid(rho=8000.0, cp=500.0, kappa=20.0), energy=Conduction(),
        domain=backend_mesh(TB, test_mesh_2d(24, 4; lengths=(0.06, 0.005), origin=(0.0, -0.005)))), Configuration(schemes=(T=Schemes(),), initial=(T=300.0,),
        solvers=(T=settings(Cg(); rtol=1e-2),), boundaries=(T=[Dirichlet(:bottom, 300.0), Zerogradient(:left), Zerogradient(:right)],)))
    isnothing(wall) || return run!(Simulation(gas...; time, output=nothing))
    run!(Simulation(; regions=(; gas, plate), interfaces=(wall=Interface(:gas => :bottom, :plate => :top; law=ConjugateHeat()),), time, output=nothing))
end
@testset "Mach 2 air over a conducting plate: Godunov and CSIMPLE take the same heat out of it" begin
    sim = supersonic(Godunov(flux=HLLC()), TotalEnergy())
    Q = collect(sim.interfaces[1].fluxes.Q)
    @test Q[1] ≈ -Q[2] rtol=1e-6
    @test Q[2] ≈ 3.03e4 rtol=1e-2
    TB.name === :cpu && @test Q[2] ≈ sum(abs, supersonic(CSIMPLE(), SensibleEnthalpy(Tref=288.15)).interfaces[1].fluxes.Q)/2 rtol=0.05
end
TB.name === :cpu && @testset "a gas state on oblique cells: the heat it sends to the plate is that of its own flux through the wall" begin
    sim = supersonic(Godunov(flux=HLLC()), TotalEnergy(); skew=0.4, iterations=200)
    side = only(sim.interfaces).sides[1]
    r, W = sim.regions.gas, only(sim.regions.gas.equations)
    SI.send!(side)
    m = SI.mesh(r)
    F = StateField((; rho=FaceScalarField(m), rhoU=FaceVectorField(m), rhoE=FaceScalarField(m)))
    own_fluxes!(F, W, filter(t -> t.flux isa ViscousFlux, W.eqn.model.terms))
    f = SI.patch_faces(r, :bottom)
    @test -only(side.coupled).flux.*m.faces.area[f] ≈ F.fields.rhoE.values[f] rtol=1e-10
end
# what a wall lets through is fixed, so the implicit march and the steady one agree
TB.name === :cpu && @testset "Godunov with $(nameof(typeof(wall))): the implicit solve and the march to the steady state" for wall ∈ (
        FixedHeatFlux(:bottom, -4e5), ExternalWall(:bottom; h=2e3, T_inf=300.0, emissivity=0.8))
    T = [values_of(supersonic(Godunov(flux=HLLC()), TotalEnergy(); wall, time), :T) for time ∈ (Steady(iterations=4000, stop_when=Converged(1e-8)),
        Transient(Euler(); dt=5e-5, iterations=60))]
    @test T[1] ≈ T[2] rtol=1e-4
end

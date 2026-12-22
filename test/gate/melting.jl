# The energy of a two-phase flow and melting: the enthalpy of a mixture and its inverse, a uniform temperature, conserved
# energy, conduction across the interface, the Stefan problem, the mushy zone, restart. On cuda and mpi one row per kernel family.
include(joinpath(@__DIR__, "common.jl"))
include(joinpath(@__DIR__, "cases.jl"))
import XCALibre.ModelPhysics as MP

errmsg(f) = try (f(); "") catch e sprint(showerror, e) end
two_phase(tb; restart=nothing, kw...) = ((model, config, sim) = metal_box(tb; kw...); Simulation(model, config; sim..., restart))
values_of(sim, name) = host_cells(TB, sim.region.domain, sim[name])

# NEW SECTION: the enthalpy of a mixture

mixture(metal, melting=nothing) = TwoPhaseMixture(metal=Newtonian(; metal..., melting), gas=Newtonian(; GAS...))

TB.name === :cpu && @testset "enthalpy of a mixture: T of ρh(T) is T, its slope the apparent heat capacity; Float32" begin
    XCALibre.Testing.test_material(mixture(LAWS, STEEL); T=(400.0, 1800.0))
    for (metal, melting) ∈ ((METAL, nothing), (METAL, STEEL), (LAWS, STEEL)), α ∈ (0.0, 0.3, 1.0), T ∈ (320.0, 1649.0, 1660.0, 1699.0, 2400.0)
        m = mixture(metal, melting)
        H(T) = MP.enthalpy_density(m, α, T, 300.0)
        @test MP.temperature(m, α, H(T), 300.0, 1000.0) ≈ T rtol=1e-12
        @test (H(T + 0.01) - H(T - 0.01))/0.02 ≈ MP.apparent_capacity(m, α, T) rtol=1e-6
        flipped = TwoPhaseMixture(gas=m.phases.gas, metal=m.phases.metal) # the second phase melts
        @test MP.temperature(flipped, 1 - α, H(T), 300.0, 1000.0) ≈ T rtol=1e-12
        T32 = MP.temperature(m, Float32(α), MP.enthalpy_density(m, Float32(α), Float32(T), 300.0), 300.0, 1000.0f0)
        @test T32 isa Float32 && isapprox(T32, T; rtol=2e-5)
    end
    @test_throws "T_solidus < T_liquidus" Melting(T_solidus=1700.0, T_liquidus=1700.0, L=1.0)
    @test_throws "one of its phases may melt" TwoPhaseMixture(a=Newtonian(; METAL..., melting=STEEL), b=Newtonian(; GAS..., melting=STEEL))
end

TB.name === :cpu && @testset "a case of two phases with energy says what it lacks" begin
    refused(; metal=METAL, gas=GAS, flow=VOF(gravity=(0.0, 0.0, 0.0)), energy=SensibleEnthalpy(Tref=300.0)) = errmsg(() ->
        XCALibre.check_physics(MP.declare(Physics(; time=Transient(), flow, energy, domain=test_mesh_2d(2, 2),
            material=TwoPhaseMixture(metal=Newtonian(; metal...), gas=Newtonian(; gas...))))))
    @test occursin("give `gas = Newtonian(...; cp, kappa)`", refused(gas=(rho=1.0, mu=1e-5)))
    @test occursin("takes `energy = SensibleEnthalpy(Tref=...)`, not InternalEnergy()", refused(energy=InternalEnergy(Tref=300.0)))
    @test occursin("constant viscosity", refused(metal=LAWS, flow=DriftFlux(gravity=(0.0, 0.0, 0.0))))
    @test occursin("reads T", refused(metal=LAWS, energy=Isothermal()))
    @test refused() == ""
end

# NEW SECTION: conservation

const LIQUIDS = (metal=(rho=1000.0, mu=1e-3, cp=4000.0, kappa=0.6), gas=(rho=2500.0, mu=1e-3, cp=800.0, kappa=1.0),
    flow=DriftFlux(diameter=1e-3, gravity=(0.0, -9.81, 0.0)))

# the energy of the box relative to Tref and the extremes of T
function energy_of(sim)
    m = sim.region.domain
    sum(host_cells(TB, m, sim[:rhoh]) .* gather_cells(TB, m, m.cell_volume)), extrema(values_of(sim, :T))
end

@testset "a uniform temperature stays uniform in a moving mixture of unequal cp: $name" for (name, kw) ∈ on_device([
        "falling metal, 3 passes" => (outer_loops=3,), "melting" => (melting=STEEL, T=1670.0), "laws" => (metal=LAWS, T=900.0),
        "drift flux" => (; LIQUIDS..., alpha=x -> x[2] < 0.05 ? 0.6 : 0.9)], [2, 4])
    T = get(kw, :T, 350.0)
    sim = run!(two_phase(TB; iterations=10, kw...))
    @test maximum(norm, host_cells(TB, sim.region.domain, sim[:U])) > 1e-4
    @test all(a -> -1e-12 <= a <= 1 + 1e-12, values_of(sim, :alpha))
    @test all(t -> isapprox(t, T; rtol=1e-9), values_of(sim, :T))
end

const SQUARE = test_mesh_2d(8, 8; lengths=(0.1, 0.1)) # orthogonal: T keeps its bounds
const STILL = (gravity=(0.0, 0.0, 0.0),)
@testset "the energy of a closed insulated box is constant, T within its bounds: $name" for (name, kw) ∈ on_device([
        "constant cp" => (T=x -> x[2] < 0.03 ? 600.0 : 400.0,), "melting" => (T=x -> x[2] < 0.03 ? 1900.0 : 1640.0, melting=STEEL),
        "laws, melting, 2 passes" => (T=x -> x[2] < 0.03 ? 1900.0 : 1640.0, melting=STEEL, metal=LAWS, outer_loops=2),
        "phases drifting past each other" => (; LIQUIDS..., alpha=x -> x[2] < 0.05 ? 0.6 : 0.9, T=x -> x[1] < 0.05 ? 320.0 : 300.0),
        "a pure metal melts and freezes, several cells a step" => (; STILL..., alpha=x -> true, dt=20.0, T=x -> x[1] < 0.03 ? 2300.0 : 1600.0,
            melting=Melting(T_solidus=1699.99, T_liquidus=1700.0, L=2.7e5))], [3])
    start = energy_of(run!(two_phase(TB; mesh=SQUARE, iterations=1, kw..., dt=1e-12)))
    last = energy_of(run!(two_phase(TB; mesh=SQUARE, iterations=20, kw...)))
    @test last[1] ≈ start[1] rtol=1e-8
    @test start[2][1] - 1e-6 <= last[2][1] && last[2][2] <= start[2][2] + 1e-6
end

TB.name === :cpu && @testset "a source of T heats the box by its power; Float32 keeps its precision" begin
    heat(TF) = two_phase(TB; mesh=test_mesh_2d(4, 4; lengths=(0.1, 0.1), float_type=TF), STILL..., melting=STEEL, T=1640.0, iterations=20, dt=0.01,
        sources=(T=((x, t) -> 2e9,),))
    start, last = (first(energy_of(run!(two_phase(TB; mesh=test_mesh_2d(4, 4; lengths=(0.1, 0.1)), STILL..., melting=STEEL, T=1640.0, iterations=1, dt=1e-12)))),
        first(energy_of(run!(heat(Float64)))))
    @test last - start ≈ 2e9*0.01*0.2 rtol=1e-8
    T64, T32 = values_of(run!(heat(Float64)), :T), values_of(run!(heat(Float32)), :T)
    @test eltype(T32) === Float32 && maximum(T64) > 1650 && isapprox(T32, T64; rtol=1e-3)
end

TB.name === :cpu && @testset "T does not depend on the reference of the enthalpy" begin
    T(Tref) = values_of(run!(two_phase(TB; Tref, metal=LAWS, melting=STEEL, iterations=10, T=x -> x[2] < 0.03 ? 1900.0 : 1640.0)), :T)
    @test T(300.0) ≈ T(1800.0) rtol=1e-8
end

TB.name === :cpu && @testset "an eddy carries the sensible heat of both phases, not the latent heat" begin
    kf, alphaf, Tf, nutf = (FaceScalarField(SQUARE) for _ ∈ 1:4)
    fill!(alphaf.values, 0.25); fill!(Tf.values, 1670.0); fill!(nutf.values, 1e-3)
    MP.turbulent_conductivity!(nutf, (; kf, alphaf, Tf, mixture=mixture(METAL, STEEL)))
    @test all(≈((0.25*7000*700 + 0.75*1500)*1e-3/0.85), kf.values)
end

# NEW SECTION: conduction and melting at rest

@testset "two layers at rest, conductivity ratio 1000: the resistances in series" begin
    q = 100/(0.05/METAL.kappa + 0.05/GAS.kappa)
    sim = run!(two_phase(TB; STILL..., mesh=test_mesh_2d(20, 2; lengths=(0.1, 0.01)), alpha=x -> x[1] < 0.05, walls=(left=400.0, right=300.0),
        iterations=3, dt=1e12))
    x = [c[1] for c ∈ test_mesh_2d(20, 2; lengths=(0.1, 0.01)).cell_centre]
    @test values_of(sim, :T) ≈ [x < 0.05 ? 400 - q*x/METAL.kappa : 300 + q*(0.1 - x)/GAS.kappa for x ∈ x] rtol=1e-8
end

# the one-phase Stefan problem: metal at its melting point, the wall hotter by ΔT; the front is at 2λ√(at), λ e^{λ²} erf λ = Ste/√π
@testset "the melting front of the Stefan problem" begin
    ΔT, n, L = 100.0, 100, 0.02
    melting = Melting(T_solidus=1700.0 - 0.1, T_liquidus=1700.0, L=2.7e5)
    λ = 0.345859 # Ste = 700*100/2.7e5
    a = METAL.kappa/(METAL.rho*METAL.cp)
    sim = run!(two_phase(TB; STILL..., mesh=test_mesh_2d(n, 1; lengths=(L, 0.001)), alpha=x -> true, metal=METAL, melting, T=1700.0 - 0.1,
        walls=(left=1700.0 + ΔT,), iterations=200, dt=0.02))
    front = sum(values_of(sim, :f_l))*L/n
    @test front ≈ 2λ*sqrt(a*4.0) rtol=0.02
end

TB.name === :cpu && @testset "ConjugateHeat joins a two-phase region to a solid: the resistances in series" begin
    metal, metal_config, _ = metal_box(TB; STILL..., iterations=1, mesh=test_mesh_2d(10, 2; lengths=(0.1, 0.01)), alpha=x -> true, walls=(left=400.0,))
    plate = (Physics(time=Transient(), material=ConductingSolid(rho=1000.0, cp=1000.0, kappa=3.0), energy=Conduction(),
        domain=test_mesh_2d(10, 2; lengths=(0.1, 0.01), origin=(0.1, 0.0))), Configuration(; schemes=(T=Schemes(),), initial=(T=350.0,),
        solvers=(T=SolverSetup(solver=Cg(), preconditioner=Jacobi(), convergence=1e-12, relax=1.0, rtol=0.0, atol=1e-12, itmax=1000),),
        boundaries=(T=[Zerogradient(:bottom), Zerogradient(:top), Dirichlet(:right, 300.0)],)))
    boundaries = (; metal_config.boundaries..., T=filter(bc -> bc.patch !== :right, metal_config.boundaries.T))
    metal_config = Configuration(; metal_config.schemes, metal_config.solvers, metal_config.initial, metal_config.algorithm, boundaries)
    sim = run!(Simulation(; regions=(metal=(metal, metal_config), plate), interfaces=(joint=Interface(:metal => :right, :plate => :left;
        law=ConjugateHeat(), rtol=1e-10),), coupling=Partitioned(iterations=50), runtime=Runtime(iterations=5, dt=1e9), output=nothing))
    q = 100/(0.1/30 + 0.1/3)
    @test collect(sim.interfaces[1].flux) ≈ [-0.01q, 0.01q] rtol=1e-6
end

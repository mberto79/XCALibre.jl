# Thin films: in the plane, on the patches of a 3D mesh, turbulent, with a temperature, and under the flow of a gas on a
# solid wall. The coupled case runs on every backend; the maths is proved on the cpu.
include(joinpath(@__DIR__, "common.jl"))
include(joinpath(@__DIR__, "cases.jl"))
import XCALibre.Simulate as SI

on(m; kw...) = backend_mesh(TB, m; kw...)
exact(; solver=Bicgstab()) = SolverSetup(; solver, preconditioner=Jacobi(), rtol=1e-12, atol=1e-15)
const ACROSS = (Periodic(:left, :right), Periodic(:back, :front))

# NEW SECTION: a film between a solid and the shear flow of a gas

# across y: a solid (cooled below), a film at rest at first and a gas under a hot lid that moves along x; periodic along x and z
const LAYERS = (solid=(d=0.01, k=1.0), film=(d=1e-3, k=0.2, nu=1e-5, rho=800.0), gas=(d=0.01, k=0.05, nu=1e-4, rho=2.0))
const LID, HOT, COLD = 0.01, 350.0, 300.0
function layers(; iterations, dt=1.0, film_energy=FilmEnergy(), law=FilmSurface(), kw...)
    (; solid, film, gas) = LAYERS
    box(n, d, y) = test_mesh_3d(3, n, 2; lengths=(0.03, d, 0.02), origin=(0.0, y, 0.0))
    fluid(l) = Newtonian(; l.nu, l.rho, cp=20.0, kappa=l.k)
    schemes, rest = (default=Schemes(),), [0.0, 0.0, 0.0]
    above = box(8, gas.d, 0.0)
    regions = (
        gas=(Physics(flow=Incompressible(), material=fluid(gas), energy=SensibleEnthalpy(Tref=COLD), domain=on(above; periodic_patches=ACROSS)),
            Configuration(; algorithm=PISO(pref=0.0), schemes, solvers=(U=exact(), p=exact(solver=Cg()), T=exact()), initial=(U=rest, p=0.0, T=COLD),
                boundaries=(U=[Wall(:top, [LID, 0, 0]), ACROSS...], p=[Zerogradient(:top), Zerogradient(:bottom), ACROSS...], T=[Dirichlet(:top, HOT), ACROSS...]))),
        film=(Physics(flow=EFM(sigma=0.0, beta=0, theta_m=0, gravity=(0.0, -9.81, 0.0)), material=fluid(film), energy=film_energy,
                domain=on(surface_mesh(above, :bottom); periodic_patches=ACROSS)),
            Configuration(; schemes, solvers=(default=exact(),), initial=(U=rest, h=film.d, T=COLD), boundaries=(U=[ACROSS...], h=[ACROSS...], T=[ACROSS...]))),
        solid=(Physics(material=ConductingSolid(rho=1.0, cp=1.0, kappa=solid.k), energy=Conduction(), domain=on(box(3, solid.d, -solid.d))),
            Configuration(; schemes, solvers=(T=exact(solver=Cg()),), initial=(T=COLD,), boundaries=(T=[Dirichlet(:bottom, COLD), Zerogradient.((:left, :right, :back, :front))...],))))
    Simulation(; regions, output=nothing, directory=shared_dir(TB), time=Transient(; dt, iterations), kw...,
        interfaces=(over=Interface(:gas => :bottom, :film; law), under=Interface(:film => :underside, :solid => :top; law=ConjugateHeat())))
end

@testset "a film between a solid and a gas: the shear, the velocity and the temperature of the layers" begin
    (; solid, film, gas) = LAYERS
    τ = LID/(gas.d/(gas.nu*gas.rho) + film.d/(film.nu*film.rho))
    q = (HOT - COLD)/(solid.d/solid.k + film.d/film.k + gas.d/gas.k)
    sim = run!(layers(iterations=30))
    U, T = (host_cells(TB, SI.mesh(sim.regions.film), sim[:film => n]) for n ∈ (:U, :T))
    @test all(u -> u ≈ SVector(τ*film.d/(2film.nu*film.rho), 0.0, 0.0), U)
    @test all(≈(COLD + q*(solid.d/solid.k + film.d/2film.k); rtol=1e-9), T)
    @test all(i -> isapprox(collect(i.fluxes.Q), 0.0006q*[-1, 1]; rtol=1e-6), sim.interfaces) # over the 0.03 × 0.02 m of the film
end

# NEW SECTION: a film on the patches of a 3D mesh

# a film on a surface mesh, with the conditions `sides` for every field and the pressure `p_gas(x)` over it
function on_wall(mesh; sides, U=[0.0, 0.0, 0.0], h, gravity=(0.0, -9.81, 0.0), turbulence=Laminar(), energy=nothing, nu=1e-5, T=(;), p_gas=nothing, dt, iterations, kw...)
    bcs = NamedTuple{(:U, :h, (isnothing(energy) ? () : (:T,))...)}(ntuple(_ -> [sides...], isnothing(energy) ? 2 : 3))
    sim = Simulation(Physics(; flow=EFM(; sigma=0.0, beta=0, theta_m=0, gravity, kw...), turbulence, energy, domain=on(mesh),
            material=Newtonian(; nu, rho=1000.0, cp=100.0, kappa=0.5)),
        Configuration(; schemes=(default=Schemes(divergence=Upwind()),), solvers=(default=exact(),), boundaries=bcs, initial=(; U, h, T...));
        time=Transient(; dt, iterations), output=nothing)
    isnothing(p_gas) || (host = p_gas.(Array(SI.mesh(sim.region).cell_centre)); n = n_owned_cells(SI.mesh(sim.region)); copyto!(sim.region.fields.p_gas.values, host[1:n]); exchange!(sim.region, sim.region.fields.p_gas)) # as an interface does
    run!(sim)
end

# ∂h/∂t + ∂(g h³ sinθ/3ν)/R∂θ = 0: h = h₀/√(1 + 2g h₀² t/(3νR)) at the top, θ = 0; a pressure g₂ρz over it adds to the weight
@testset "a film drains from the top of a cylinder, the weight $name" for (name, g, p_gas) ∈ (("its own", 9.81, nothing), ("half a pressure, on 1 bar", 4.905, x -> 1e5 + 4905.0*x[3]))
    R, h₀, ν, t = 0.05, 1e-4, 1e-5, 5.0
    mesh = test_mesh_3d(40, 1, 2; lengths=(π, 0.005, 0.01), origin=(-π/2, 0.0, 0.0))
    mesh.node_coords .= map(((θ, y, z),) -> SVector((R + y)*sin(θ), -z, (R + y)*cos(θ)), mesh.node_coords)
    around = surface_mesh(XCALibre.Mesh.compute_geometry!(mesh), :bottom)
    @test sum(around.cell_volume) ≈ π*R*0.01 rtol=1e-3
    @test all(((n, x),) -> n ⋅ normalize(SVector(x[1], 0.0, x[3])) > 0.999, zip(around.cell_normal, around.cell_centre))
    sim = on_wall(around; sides=[Extrapolated(:left), Extrapolated(:right), Zerogradient(:back), Zerogradient(:front)], h=h₀, nu=ν, gravity=(0.0, 0.0, -g), p_gas, dt=0.1, iterations=50)
    h, U = (host_cells(TB, SI.mesh(sim.region), sim[n]) for n ∈ (:h, :U))
    top = argmax(i -> around.cell_centre[i][3], eachindex(around.cell_centre))
    @test h[top] ≈ h₀/sqrt(1 + 2*9.81*h₀^2*t/(3ν*R)) rtol=0.01
    @test maximum(((u, n),) -> abs(u ⋅ n), zip(U, around.cell_normal)) < 1e-15
end

struct DoubleFriction <: AbstractFilmClosure end
XCALibre.ModelPhysics.wall_friction(::DoubleFriction, u, h, ν) = 6ν/h

if TB.name === :cpu
    @testset "the laws of a film in a kernel: inferred, no allocation; a restart continues as the straight run" begin
        sim = run!(layers(iterations=6))
        for i ∈ sim.interfaces, s ∈ i.sides, c ∈ s.coupled
            XCALibre.Testing._interface_checks(c.condition, s)
        end
        directory = shared_dir(TB)
        run!(layers(; iterations=3, directory, checkpoint=Checkpoint(every=Iterations(3))))
        again = run!(layers(; iterations=6, directory, restart=LatestCheckpoint()))
        @test all(at -> XCALibre.Fields.arrays(again[at]) == XCALibre.Fields.arrays(sim[at]), (:film => :U, :film => :h, :film => :T, :gas => :T, :solid => :T))
    end

    @testset "a film on a patch of a 3D mesh is the film in the plane" begin
        wall = surface_mesh(test_mesh_3d(12, 4, 1; lengths=(0.05, 0.004, 0.002)), :back) # its normal along z, as that of the plane
        run_on(mesh) = ((model, config, kw) = film(TB; iterations=5, periodic=true, mesh, ridge=x -> x[1] > 0.02 ? 0.3 : 0.0); run!(Simulation(model, config; kw...)))
        plane = test_mesh_2d(12, 4; lengths=(0.05, 0.004))
        a, b = run_on(plane), run_on(wall)
        same = [argmin(j -> norm(wall.cell_centre[j] - x), eachindex(wall.cell_centre)) for x ∈ plane.cell_centre]
        @test maxdiff(a[:h].values, b[:h].values[same]) < 1e-12*scale(a[:h].values)
        U, V = (host_cells(TB, SI.mesh(s.region), s[:U]) for s ∈ (a, b))
        @test maxdiff(U, V[same]) < 1e-11*scale(U)
    end

    @testset "the film on a closed surface keeps its volume; a drain takes what the film loses" begin
        box = test_mesh_3d(4, 4, 4; lengths=(0.02, 0.02, 0.02))
        closed = surface_mesh(box, :left, :right, :bottom, :top, :back, :front)
        volume(sim) = sum(sim[:h].values .* SI.mesh(sim.region).cell_volume)
        sim = on_wall(closed; sides=[], h=x -> 1e-4*(1 + 30x[1]), dt=1e-3, iterations=20)
        @test isempty(closed.boundaries)
        @test volume(sim) ≈ sum(1e-4*(1 + 30x[1])*V for (x, V) ∈ zip(closed.cell_centre, closed.cell_volume)) rtol=1e-12
        floor = surface_mesh(split_patch(box, :bottom, :drain, x -> norm(x - SVector(0.01, 0.0, 0.01)) < 0.0075), :bottom)
        @test sum(floor.cell_volume) ≈ 0.02^2 - 0.01^2
        sides = [Wall.((:left, :right, :back, :front))..., Extrapolated(:drain)]
        a, b = (on_wall(floor; sides, h=1e-3, gravity=(2.0, -9.6, 0.0), dt=1e-3, iterations) for iterations ∈ (9, 10))
        out = sum(b.region.fields.film_flux.values[f] for p ∈ floor.boundaries if p.name === :drain for f ∈ p.IDs_range)
        @test volume(a) - volume(b) ≈ 1e-3*out rtol=1e-6
        @test out > 0
    end

    # NEW SECTION: the profile across the film

    # down a wall that moves with W: the weight is held by the friction, 3ν(U - W)/h² or 0.0396 (4Re)^(-1/4) (U - W)²/h
    @testset "a film falls on a moving wall: laminar, and turbulent above Re = 500" begin
        wall, sides = surface_mesh(test_mesh_3d(1, 4, 4), :left), [Periodic(:bottom, :top), Periodic(:back, :front)]
        fall(h, turbulence; ν=1e-6) = (sim = on_wall(connect(wall, sides); sides, h, nu=ν, turbulence, wall_motion=(0.0, 0.5, 0.0), dt=10.0, iterations=40); 0.5 - sim[:U].y.values[1])
        @test fall(1e-4, Laminar()) ≈ 9.81*1e-8/3e-6 rtol=1e-6
        @test fall(1e-4, FilmTurbulence()) ≈ fall(1e-4, Laminar()) # Re = 3
        V = fall(1e-3, FilmTurbulence())
        @test V*1e-3/1e-6 > 1000
        @test fall(1e-3, DoubleFriction()) ≈ fall(1e-3, Laminar())/2 # a closure of the user's
        @test 0.0396*(4V*1e-3/1e-6)^(-1/4)*V^2 ≈ 9.81e-3 rtol=1e-5
    end

    # NEW SECTION: the temperature

    @testset "the temperature of a film: heated by its wall, at the temperature of its wall, dry" begin
        floor, sides = surface_mesh(test_mesh_3d(4, 1, 2), :bottom), Zerogradient.((:left, :right, :back, :front))
        T(energy; h=1e-3, iterations=5) = on_wall(floor; sides, h, energy, T=(T=300.0,), dt=0.1, iterations)[:T].values
        film = on_wall(floor; sides, h=1e-3, energy=FilmEnergy(), T=(T=300.0,), dt=0.1, iterations=1)
        @test XCALibre.ModelPhysics.heat_scale(film.region.models) ≈ 1000*100 # its equation is that of hT; `HeatFlow` is in W
        @test all(≈(300 + 1e4*0.5/(1000*100*1e-3)), T(FilmEnergy(q_wall=1e4))) # q t/ρcₚh
        # ∂T/∂t = (2k/h)(T_w - T)/ρcₚh, by Euler's steps
        @test all(≈(350 - 50/(1 + 0.1*2*0.5/(1e5*1e-6))^5), T(FilmEnergy(T_wall=350.0)))
        @test all(≈(350.0), T(FilmEnergy(T_wall=350.0); h=0.0)) && all(≈(300.0), T(FilmEnergy(q_wall=1e4); h=0.0))
    end

    # NEW SECTION: the film in the plane

    @testset "the outer passes of a film step converge" begin
        h(outer_loops) = ((model, config, kw) = film(TB; iterations=5, outer_loops, ridge=x -> x[1] > 0.02 ? -1.0 : 0.0);
            run!(Simulation(model, config; kw...))[:h].values)
        h1, h2, h8 = h(1), h(2), h(8)
        @test norm(h2 - h8) < 0.2norm(h1 - h8)
    end

    # pressure, surface tension, wetting and drag of the film cross a pair as an interior face
    @testset "film ridge across a periodic seam moves as away from it" begin
        mesh = test_mesh_2d(6, 8; lengths=(0.05, 0.004))
        function solution(y0)
            model, config, kw = film(TB; iterations=5, periodic=true, mesh, ridge=x -> mod(x[2] - y0, 0.004) < 0.001 ? 0.5 : 0.0)
            sim = cd(() -> run!(Simulation(model, config; kw...)), mktempdir())
            host_cells(TB, model.domain, sim[:U]), host_cells(TB, model.domain, sim[:h])
        end
        key(c) = round.(Int, (c[1]/0.05*12, mod(c[2], 0.004)/0.00025))
        cell = Dict(key(c.centre) => i for (i, c) ∈ enumerate(mesh.cells))
        shifted = [cell[key(c.centre - SVector(0.0, 0.0015, 0.0))] for c ∈ mesh.cells]
        (Useam, hseam), (Umid, hmid) = solution(-0.0005), solution(0.001)
        @test maximum(u -> abs(u[2]), Umid) > 1e-3*scale(Umid) # the ridge spreads across the seam
        @test maxdiff(Umid, Useam[shifted]) < 1e-11*scale(Umid)
        @test maxdiff(hmid, hseam[shifted]) < 1e-11*scale(hmid)
    end

    @testset "the flux that carries the momentum is what moved the thickness" begin
        model, config, kw = film(TB; iterations=1, periodic=true, mesh=test_mesh_2d(6, 8; lengths=(0.05, 0.004)), ridge=x -> x[2] < 0.002 ? 0.5 : 0.0)
        sim = Simulation(model, config; kw...)
        of_cells(φ) = host_cells(TB, model.domain, φ)
        h₀ = of_cells(sim[:h])
        cd(() -> run!(sim), mktempdir())
        divF = ScalarField(XCALibre.Simulate.mesh(sim.region)); div!(divF, sim[:film_flux], XCALibre.Simulate.mesh(sim.region))
        rate = (of_cells(sim[:h]) .- h₀)./1e-4
        @test maximum(abs, rate .+ of_cells(divF)) < 1e-9*maximum(abs, rate) # the solves are to 1e-8
    end

    # inclined plate, h and U fixed at the inlet, σ = 0: main fef95b73 gave max|Δh|/h_N = 1.06e-3, max|ΔUx|/U_N = 5.5e-4
    # between Δt = 5e-5 and 6e-4; 2e-4 and 6e-4 differ by 3.9e-5 in h
    function film_run(dt; tend=0.5, σ=0.0, nx=50)
        mesh = test_mesh_2d(nx, 4; lengths=(0.05, 0.004))
        nu, rho, g, ϕ = 0.001003/998.2, 998.2, 9.81, 30
        hN = (3nu*(25.53e-5/0.51)/(g*sind(ϕ)))^(1/3)
        UN = 25.53e-5/0.51/hN
        model = Physics(flow=EFM(sigma=σ, beta=1, theta_m=75, gravity=(g*sind(ϕ), 0.0, -g*cosd(ϕ))),
            material=Newtonian(nu=nu, rho=rho), domain=mesh)
        ex = (Extrapolated(:right), Extrapolated(:bottom), Extrapolated(:top))
        s() = SolverSetup(solver=Bicgstab(), rtol=0.0, atol=1e-12)
        config = Configuration(solvers=(U=s(), h=s()), schemes=(U=Schemes(divergence=Upwind()), h=Schemes(divergence=LUST())),
            boundaries=(U=[Dirichlet(:left, [UN/1.5, 0.0, 0.0]), ex...], h=[Dirichlet(:left, 1.5hN), ex...]),
            initial=(U=[UN, 0.0, 0.0], h=hN))
        sim = run!(Simulation(model, config; time=Transient(; dt, iterations=round(Int, tend/dt)), output=nothing))
        sim[:h].values./hN, sim[:U].x.values./UN
    end

    @testset "a film enters a dry plate where its thickness is given" begin
        model, config, kw = film(TB; iterations=20, mesh=test_mesh_2d(12, 2; lengths=(0.05, 0.004)), ridge=x -> -1.0)
        sim = cd(() -> run!(Simulation(model, config; kw...)), mktempdir())
        h, h_in = host_cells(TB, model.domain, sim[:h]), last(sim.region.numerics.boundaries.h[1].value)
        @test h[1] > 0.1h_in && h[12] == 0
    end

    @testset "film steady state independent of Δt; σ = 0 survives a localised initial residual" begin
        (h1, u1), (h2, u2) = film_run(2e-4), film_run(6e-4)
        @test all(isfinite, h1) && all(isfinite, h2)
        @test maximum(abs.(h1 .- h2)) < 2e-4 && maximum(abs.(u1 .- u2)) < 1e-5
        # the uniform start is a discrete steady state away from the inlet: BiCGStab broke down (NaN)
        (h0, u0), (h3, u3) = film_run(2.5e-5; tend=5e-5, nx=100), film_run(2.5e-5; tend=5e-5, nx=100, σ=1e-12)
        @test all(isfinite, h0) && all(isfinite, u0)
        @test maximum(abs.(h0 .- h3)) < 1e-9 && maximum(abs.(u0 .- u3)) < 1e-9
    end

    @testset "what a film cannot take is refused by name" begin
        refusal(f) = try (f(); "") catch e sprint(showerror, e) end
        given(; kw...) = ((m, c, k) = film(TB; iterations=1, kw...); refusal(() -> Simulation(m, c; k...)))
        @test occursin("energy = FilmEnergy(", given(energy=SensibleEnthalpy(Tref=288.15)))
        @test occursin("cp, kappa", given(energy=FilmEnergy()))
        box = test_mesh_3d(2, 2, 2)
        @test occursin("leave `T_wall` out", refusal(() -> layers(iterations=1, film_energy=FilmEnergy(T_wall=300.0))))
        @test occursin("ConjugateHeat() its `:underside`", refusal(() -> layers(iterations=1, law=ConjugateHeat())))
        @test occursin("no patch :flor", refusal(() -> surface_mesh(box, :flor)))
        @test occursin("3D mesh", refusal(() -> surface_mesh(test_mesh_2d(2, 2), :left)))
        @test occursin("no face", refusal(() -> split_patch(box, :bottom, :drain, x -> false)))
    end
end

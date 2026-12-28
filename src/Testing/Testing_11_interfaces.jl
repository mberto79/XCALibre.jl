"""
    slab_regions(; kappa=(1.0, 100.0), refine=1, on_backend=identity, float_type=Float64)

Two conducting slabs in contact, 400 K at the far end of the first and 300 K at that of the second: the `regions` of a
`Simulation`, `a` on `0 <= x <= 0.5` and `b` on `0.5 <= x <= 0.8`, joined by an `Interface(:a => :right, :b => :left; ...)`.
`kappa` is their conductivity (W/m/K), `refine` divides the cells in each direction and `on_backend(mesh)` moves their meshes to a backend.
"""
function slab_regions(; kappa=(1.0, 100.0), refine=1, on_backend=identity, float_type=Float64)
    TF = float_type
    slab(x, L, n, k, hot, T, free) = (domain = on_backend(test_mesh_2d(n*refine, 3refine; lengths=(L, 0.1), origin=(x, 0.0), float_type=TF));
        (Physics(; material=ConductingSolid(rho=1.0, cp=1.0, kappa=k), energy=Conduction(), domain),
        Configuration(schemes=(T=Schemes(),), solvers=(T=SolverSetup(preconditioner=Jacobi(), rtol=eps(TF)^0.75),), boundaries=(T=[Dirichlet(hot, T); Zerogradient.(free)],), initial=(T=350.0,))))
    (a=slab(0.0, 0.5, 5, kappa[1], :left, 400.0, [:bottom, :top]), b=slab(0.5, 0.3, 4, kappa[2], :right, 300.0, [:bottom, :top]))
end

"""
    test_interface(law; regions=slab_regions, sides=(:a => :right, :b => :left), iterations=400, rtol=1e-8)

Conformance tests of an interface law (`?AbstractInterfaceLaw` has the contract) on the two regions `regions()` returns,
coupled on the patches `sides`, run as a `@testset`:

- the contract: its coupled fields are names; the law, what it sends and its flux are inferred and allocation-free at
  every face, `sent` with the names of `sends`;
- a run of at most `iterations` ends with the fluxes of the two sides equal and opposite, within `rtol`;
- the two sides in the other order give the same fields;
- `restore_state!` gives the laws of another run the `checkpoint_state` of those of this one.
"""
function test_interface(law::Simulate.AbstractInterfaceLaw; regions=slab_regions, sides=(:a => :right, :b => :left),
        iterations=400, rtol=1e-8)
    run(sides, coupling) = cd(mktempdir()) do
        run!(Simulation(; regions=regions(), interfaces=(tested=Interface(sides...; law=deepcopy(law), rtol),), output=nothing,
            coupling, time=Steady(; iterations, stop_when=Converged(1e-9))))
    end
    @testset "test_interface $(nameof(typeof(law)))" begin
        @test Simulate.coupled_fields(law) isa Tuple{Vararg{Symbol}} && Simulate.sends(law) isa Tuple{Vararg{Symbol}}
        sim = run(sides, Partitioned(passes=5))
        i = only(sim.interfaces)
        for s ∈ i.sides, c ∈ s.coupled
            _interface_checks(c.condition, s)
        end
        @test sim.log.tested.imbalance[end] <= rtol
        @test all(((q, q_other),) -> isapprox(q, -q_other; rtol=10rtol, atol=floatmin()), i.fluxes)
        turned = run(reverse(sides), Monolithic(passes=5))
        @test isempty(turned.joint) != Simulate.has_exchange(only(turned.interfaces).sides..., law)
        same(x, y) = all(map((a, b) -> isapprox(a, b; rtol=100rtol, nans=true), _arrays(x), _arrays(y)))
        @test all(sides) do (region, _)
            all(n -> same(turned[region => n], sim[region => n]), Simulate.coupled_fields(law))
        end
        laws(sim, sides) = [c.condition.law for s ∈ sides(only(sim.interfaces).sides) for c ∈ s.coupled]
        for (used, other) ∈ zip(laws(sim, identity), laws(turned, reverse))
            state = deepcopy(Simulate.checkpoint_state(used))
            @test (Simulate.restore_state!(other, state); isequal(Simulate.checkpoint_state(other), state))
        end
    end
end

function _interface_checks((; law, side, patch)::Simulate.InterfaceCondition, s)
    data, (; faces, boundary_cellsID) = patch.data, s.geometry
    film = Simulate.on_film(s) # which takes no condition
    face(i) = (f = patch.faces[i]; BoundaryFace(faces, f, boundary_cellsID[f], i))
    f1 = face(1)
    @test film || (@inferred Simulate.boundary_laws(law, side, f1, data)) isa BoundaryResponse
    @test (@inferred Simulate.coupled_flux(law, side, f1, data)) isa eltype(faces.area)
    @test all(f -> _allocations(f, law, side, f1, data) == 0, ((film ? () : (Simulate.boundary_laws,))..., Simulate.sent, Simulate.coupled_flux))
    @test all(eachindex(patch.faces)) do i
        given = @inferred Simulate.sent(law, side, face(i), data)
        keys(given) == Simulate.sends(law, side) && all(isfinite, given) && isfinite(Simulate.coupled_flux(law, side, face(i), data))
    end
end

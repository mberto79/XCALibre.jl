# Derivatives of a run: dual numbers through a case (value_type), the transposed linear solve and the discrete adjoint,
# each against central differences and against the other; what cannot carry them is refused.
include(joinpath(@__DIR__, "transport_case.jl"))
using XCALibre.Equations: assemble_system!, product!

const FLAT = on(test_mesh_2d(12, 4; lengths=(1.0, 0.3)))

@testset "forward, adjoint and differences agree: $name" for (name, setup, u) ∈ on_device([
        ("Bicgstab, Jacobi", tight(), 1.0),
        ("Gmres, Jacobi", tight(solver=Gmres()), 1.0),
        ("Bicgstab, DILU", tight(preconditioner=DILU()), 1.0),
        ("Cg, AMG", tight(solver=Cg(), preconditioner=AMG()), 0.0)], TB.name === :mpi ? [1, 3, 4] : 1:1)
    f = gradient(p -> J(p, FLAT; setup, u), P0)
    @test f ≈ central(p -> J(p, FLAT; setup, u), P0) rtol=1e-7
    @test adjoint_gradient(p -> transport(p, FLAT; setup, u), energy, P0) ≈ f rtol=1e-10
end

@testset "an explicit integrator and a source of the parameters" begin
    kw = (integrator=SSPRK3(), runtime=Runtime(iterations=5, dt=1e-4))
    @test gradient(p -> J(p, FLAT; kw...), P0) ≈ central(p -> J(p, FLAT; kw...), P0) rtol=1e-7
end

TB.name === :cpu && @testset "second derivatives" begin
    f(p) = J(p, FLAT)
    for p ∈ (P0, [0.2, 0.0]) # and where the first derivatives vanish
        @test ForwardDiff.hessian(f, p) ≈ stack(central(q -> gradient(f, q)[j], p) for j ∈ 1:2) rtol=1e-7
    end
end

TB.name === :cpu && @testset "the adjoint reads the conditions at the time of the run" begin
    boundaries(p) = (phi=[DirichletFunction(:left, (x, t, i) -> p[2]*min(t, 1.0)), Dirichlet(:right, 0.0), Zerogradient(:bottom), Zerogradient(:top)],)
    @test adjoint_gradient(p -> transport(p, FLAT; boundaries=boundaries(p)), energy, P0) ≈ gradient(p -> J(p, FLAT; boundaries=boundaries(p)), P0) rtol=1e-10
end

@testset "derivatives of the field equal those on the CPU" begin
    on_backend(rtol=1e-10) do tb
        m = tb.name === TB.name ? FLAT : backend_mesh(tb, test_mesh_2d(12, 4; lengths=(1.0, 0.3)))
        φ = host_cells(tb, m, run!(transport(seeded(P0), m))[:phi])
        [SVector(ForwardDiff.value(x), ForwardDiff.partials(x)...) for x ∈ φ]
    end
end

@testset "transposed solve: ⟨A v, λ⟩ = ⟨v, Aᵀ λ⟩" begin
    e = only(run!(transport(P0, FLAT)).regions.main.equations)
    assemble_system!(e; relaxation=nothing)
    v, Av, λ = zero(e.unknown), zero(e.unknown), zero(e.unknown)
    v.values .= getindex.(FLAT.cells.centre, 1) .^ 2 .+ getindex.(FLAT.cells.centre, 2)
    product!(Av, e, v)
    g = cos.(getindex.(FLAT.cells.centre, 1))
    @test linsolve_transpose!(λ, e, g).converged
    inner(a, b) = XCALibre.Solve.global_sum(sum(XCALibre.Solve.owned(FLAT, a .* b)), FLAT)
    @test inner(Av.values, λ.values) ≈ inner(v.values, g) rtol=1e-10
end

# NEW SECTION: a flow, its derivatives converged with it

const CAVITY = on(test_mesh_2d(8, 8; jitter=0.1))
const WALLS = [:left, :right, :bottom]
function cavity(p; iterations=300, time=Steady(), algorithm=nothing, solver=Cg(), kw...)
    ν, lid = p
    s(solver, relax) = SolverSetup(; solver, preconditioner=Jacobi(), convergence=1e-10, relax, rtol=1e-3, atol=1e-15)
    transient = time isa Transient
    model = Physics(; time, flow=Incompressible(), material=Newtonian(nu=ν), domain=CAVITY)
    config = Configuration(; algorithm, solvers=(U=s(Bicgstab(), transient ? 1.0 : 0.8), p=s(solver, transient ? 1.0 : 0.3)),
        schemes=(U=Schemes(), p=Schemes()), initial=(U=[0.0, 0.0, 0.0], p=0.0),
        boundaries=(U=[Wall(:top, [lid, zero(lid), zero(lid)]); Wall.(WALLS, Ref([0.0, 0.0, 0.0]))], p=Wall.([:top; WALLS])))
    run!(Simulation(model, config; runtime=Runtime(; iterations, kw...), output=nothing, value_type=eltype(p)))
end
function kinetic(p; kw...)
    U, m = cavity(p; kw...)[:U], CAVITY
    XCALibre.Solve.global_sum(sum(XCALibre.Solve.owned(m, (U.x.values .^ 2 .+ U.y.values .^ 2) .* m.cells.volume)), m)
end

@testset "a flow: $name" for (name, kw) ∈ on_device([
        ("SIMPLE", (;)),
        ("SIMPLEC", (algorithm=SIMPLEC(),)),
        ("PISO", (time=Transient(), iterations=10, dt=0.02))], 1:1)
    p = [0.05, 1.0]
    @test gradient(q -> kinetic(q; kw...), p) ≈ central(q -> kinetic(q; kw...), p; h=1e-4) rtol=1e-5
end

# NEW SECTION: what is refused

if TB.name === :cpu
    @testset "refused with a reason" begin
        d = seeded(P0)
        for precision ∈ (MixedF32(), MixedF16())
            @test contains(errmsg(() -> transport(d, FLAT; setup=tight(; precision))), "full precision")
        end
        @test contains(errmsg(() -> transport(d, FLAT; output=Output())), "output=nothing")
        @test contains(errmsg(() -> cavity(d; algorithm=Coupled(), time=Transient(), dt=0.02, solver=Bicgstab())), "Coupled() cannot carry")
        @test contains(errmsg(() -> transport([ForwardDiff.Dual{:p}(Float32(x), 1f0) for x ∈ P0], FLAT)), "float type of the mesh")
        @test contains(errmsg(() -> adjoint_gradient(p -> transport(p, FLAT; integrator=SSPRK3(), runtime=Runtime(iterations=1, dt=1e-4)), energy, P0)), "steady equation")
        @test contains(errmsg(() -> adjoint_gradient(cavity, energy, [0.05, 1.0])), "of a scalar")
        @test contains(errmsg(() -> transport(d, FLAT; monitors=Probe(:phi, (0.5, 0.1, 0.0)))), "`monitors`")
        @test contains(errmsg(() -> adjoint_gradient(p -> transport(p, FLAT; setup=tight(rtol=1e-2)), energy, P0)), "converged run")
        skewed = test_mesh_2d(8, 8; jitter=0.2)
        ENZYME = Base.get_extension(XCALibre, :XCALibreEnzymeExt) # loaded by adjoint.jl in a session that ran it
        slow = Runtime(iterations=100)
        isnothing(ENZYME) && @test contains(errmsg(() -> adjoint_gradient(p -> transport(p, skewed; runtime=slow, setup=tight(convergence=1e-10)), energy, P0)), "using Enzyme")
        @test contains(errmsg(() -> adjoint_gradient(1, 2)), "needs ForwardDiff")
    end
    @testset "a derivative that is only round-off is zero, and the run converges" begin
        sim = run!(transport(seeded([0.2, 0.3]), FLAT; right=0.3, initial=(phi=0.3,)))
        @test sim.status === :converged && all(x -> iszero(ForwardDiff.partials(x, 1)), sim[:phi].values)
    end
    @testset "the geometry keeps its type and its arrays" begin
        m = with_value_type(FLAT, ForwardDiff.Dual{:p,Float64,1})
        @test m.cell_volume === FLAT.cell_volume && m.face_gDiff === FLAT.face_gDiff
        @test eltype(ScalarField(m).values) === value_type(m) !== value_type(FLAT) && with_value_type(FLAT, Float64) === FLAT
    end
end

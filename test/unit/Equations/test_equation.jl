using XCALibre
using XCALibre.Testing: test_mesh_2d
using Test

@testset "Equation: bind checks, solve!, relax! and show" begin
    mesh = test_mesh_2d(8, 4)
    p, q, s = ScalarField(mesh), ScalarField(mesh), ScalarField(mesh)
    bcs = assign(region=mesh, (p = [Dirichlet(:left, 0.0), Dirichlet(:right, 1.0), Zerogradient(:bottom), Zerogradient(:top)],)).p
    solver = SolverSetup(solver=Cg(), preconditioner=Jacobi(), convergence=1e-10, relax=0.5, rtol=0.0, atol=1e-14)
    runtime = Runtime(iterations=1, write_interval=-1, time_step=1)
    one = ConstantScalar(1.0)
    kw = (; name=:p, mesh, bcs, schemes=Schemes(), solver, runtime)

    # Laplace with p = 0 and 1 at the ends: the solution is linear in x
    p_eqn = Equation(-Laplacian(one, p) == -Source(s); kw..., relaxation=Explicit())
    @test_throws ArgumentError relax!(p_eqn)
    stats = solve!(p_eqn)
    @test stats isa SolveStats && stats.initial_residual > 0
    x = [c.centre[1] for c ∈ mesh.cells]
    @test maximum(abs, p.values .- x) < 1e-8
    relax!(p_eqn) # from the zero field before the solve, factor 0.5
    @test maximum(abs, p.values .- 0.5 .* x) < 1e-8
    @test_throws ArgumentError relax!(p_eqn)
    solve!(p_eqn)
    @test maximum(abs, p.values .- x) < 1e-8

    shown = sprint(show, MIME"text/plain"(), p_eqn)
    @test occursin("Equation for p (scalar)", shown) && occursin("Laplacian", shown) && occursin("Explicit()", shown)
    @test sprint(show, p_eqn) == "Equation(p)"

    @test_throws ArgumentError relax!(Equation(-Laplacian(one, p) == 0; kw...))
    @test_throws ArgumentError Equation(Time(p) + Time(p) - Laplacian(one, p) == 0; kw...)
    @test_throws ArgumentError Equation(-Laplacian(one, p) - Laplacian(one, q) == 0; kw...)
    ∇p = Grad(p; mesh, bcs)
    @test_throws ArgumentError Equation(-Laplacian(one, p) == 0; kw..., correctors=1)
    @test_throws ArgumentError Equation(-Laplacian(one, p) == 0; kw..., schemes=Schemes(laplacian=Orthogonal()),
        correctors=1, grad=∇p)
    @test Equation(-Laplacian(one, p) == 0; kw..., relaxation=Explicit(), correctors=1, grad=∇p).correctors == 1

    # a convection scheme that needs a gradient gets one; its face correction is never dropped
    flux = FaceScalarField(mesh)
    c_eqn = Equation(Divergence(flux, p) - Laplacian(one, p) == 0; kw..., schemes=Schemes(divergence=LinearUpwind()))
    @test c_eqn.eqn.model.terms[1].grad isa Grad
end

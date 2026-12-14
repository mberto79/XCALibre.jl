using XCALibre
using XCALibre.Testing: test_mesh_2d
using Test

@testset "Bindings: identical requests bind to one object" begin
    mesh = test_mesh_2d(6, 6)
    U, p, Hv = VectorField(mesh), ScalarField(mesh), VectorField(mesh)
    boundaries = assign(region=mesh, (
        U = [Dirichlet(:left, [1.0, 0.0, 0.0]), Zerogradient(:right), Wall(:bottom, [0.0, 0.0, 0.0]), Wall(:top, [0.0, 0.0, 0.0])],
        p = [Zerogradient(:left), Dirichlet(:right, 0.0), Wall(:bottom), Wall(:top)]))
    schemes = (U = Schemes(divergence=LinearUpwind(), limiter=MFaceBased(mesh)), p = Schemes())
    b = Bindings(; mesh, schemes, boundaries, fields=(; U, p))

    ∇U = bind!(b, grad(U))
    @test ∇U isa Grad && ∇U.bcs === boundaries.U && ∇U.limiter === schemes.U.limiter
    @test bind!(b, grad(U)) === ∇U
    @test bind!(b, grad(U; limited=false)) !== ∇U
    @test bind!(b, grad(U; limited=false)) === bind!(b, grad(U; limited=false))
    @test bind!(b, grad(p)) !== ∇U

    # a second solver setup with another limiter for U binds its own gradient
    b2 = Bindings(; mesh, schemes=(; schemes..., U = Schemes(divergence=LinearUpwind())), boundaries, fields=(; U, p))
    @test bind!(b2, grad(U)).limiter !== ∇U.limiter

    Hvf = bind!(b, face(Hv; bcs=U))
    @test Hvf isa FaceView && Hvf.bcs === boundaries.U && bind!(b, face(Hv; bcs=U)) === Hvf
    @test bind!(b, face(Hv)) !== Hvf && bind!(b, face(Hv)).bcs === nothing

    mdotf = FaceScalarField(mesh)
    d = bind!(b, div(mdotf))
    @test d isa Div && bind!(b, div(mdotf)) === d
    @test bind!(b, div(mdotf; result=p)).result === p

    @test_throws ArgumentError bind!(b, grad(Hv))

    # an equation reads the declared gradient; its ViscousStress term needs one
    nu = FaceScalarField(mesh)
    eq(bindings; region=nothing) = Equation(Divergence(mdotf, U) - ViscousStress(nu, U) == 0; name=:U, region, mesh,
        bcs=boundaries.U, schemes=schemes.U, solver=SolverSetup(solver=Bicgstab(), preconditioner=Jacobi(),
        convergence=1e-8, relax=0.8), runtime=Runtime(iterations=1, write_interval=-1, time_step=1), bindings)
    U_eqn = eq(b)
    @test U_eqn.stress.grad === ∇U
    @test occursin("ViscousStress", sprint(show, MIME"text/plain"(), U_eqn))
    @test U_eqn.eqn.model.terms[1].grad === ∇U.result
    @test_throws ArgumentError eq(nothing)
    @test U_eqn.stress.cell === nothing
    # bound in a region, the term reads the cell view declared there for its face viscosity
    region = Region(:main, mesh, Clock(), (;), nothing)
    nuc = ConstantScalar(1e-3)
    cell_view!(region, nu, nuc)
    U_eqn = eq(b; region)
    @test U_eqn.stress.cell === nuc && region.equations == [U_eqn]
end

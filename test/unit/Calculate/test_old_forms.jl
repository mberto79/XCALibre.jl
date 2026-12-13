using XCALibre
using XCALibre.Testing
using Test

# 0.7.2 user-script forms (src/deprecations.jl) give the results of the bound forms until 0.8.0
@testset "old gradient, limiter and divergence forms" begin
    mesh = test_mesh_2d(6, 5; skew=0.2, jitter=0.1)
    config = Configuration(solvers=nothing, schemes=nothing, boundaries=nothing,
        hardware=Hardware(backend=CPU(), workgroup=4),
        runtime=Runtime(iterations=1, write_interval=-1, time_step=1))
    BCs = assign(region=mesh, (phi=[Dirichlet(:left, 1.0), Zerogradient(:right),
        Zerogradient(:bottom), Dirichlet(:top, 0.0)],))
    phi = ScalarField(mesh)
    phi.values .= [sin(3c[1]) + c[2]^2 for c ∈ mesh.cell_centre]
    for S ∈ (Gauss, LeastSquares)
        old = Grad{S}(phi)
        phif = FaceScalarField(mesh)
        grad!(old, phif, phi, BCs.phi, 0.0, config)
        limit_gradient!(FaceBased(mesh), old, phi, config)
        new = Grad(phi; mesh, scheme=S(), limiter=FaceBased(), bcs=BCs.phi)
        grad!(new)
        @test old.result.x.values == new.result.x.values
        @test old.result.y.values == new.result.y.values
        @test limit_gradient!(nothing, old, phi, config) === nothing
    end
    phif = FaceScalarField(mesh)
    interpolate!(phif, phi)
    old = Grad{Gauss}(phif)
    grad!(old, phif, config)
    new = Grad(phi; mesh, bcs=nothing, buffer=phif)
    grad!(new)
    @test old.result.x.values == new.result.x.values
    psif = FaceScalarField(mesh)
    psif.values .= mesh.face_area
    d_old = ScalarField(mesh)
    div!(d_old, psif, config)
    d_new = Div(psif; mesh)
    div!(d_new)
    @test d_old.values == d_new.result.values
end

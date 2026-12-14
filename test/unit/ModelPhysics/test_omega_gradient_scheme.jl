using XCALibre
using Test

# ∇ω feeds the cross-diffusion term of KOmegaSST and KOmegaLKE, so it must use the omega gradient
# scheme; a different pressure scheme tells the two apart.

@testset "∇ω uses the omega gradient scheme" begin
    mesh = UNV2D_mesh(joinpath(pkgdir(XCALibre, "examples/0_GRIDS"),
                               "flatplate_2D_lowRe.unv"), scale=0.001)
    hardware = Hardware(backend=CPU(), workgroup=1024)
    k0, kl0, ω0 = 0.0575, 0.0115, 275.0

    for turbulence ∈ (RANS{KOmegaSST}(walls=(:wall,)), RANS{KOmegaLKE}(Tu=0.01, walls=(:wall,)))
        model = Physics(
            time       = Steady(),
            fluid      = Fluid{Incompressible}(nu=1.48e-5),
            turbulence = turbulence,
            energy     = Energy{Isothermal}(),
            domain     = mesh,
        )
        BCs = assign(region=mesh, (
            U     = [Dirichlet(:inlet, [5.4, 0.0, 0.0]), Zerogradient(:outlet), Wall(:wall, [0.0, 0.0, 0.0]), Extrapolated(:top)],
            p     = [Zerogradient(:inlet), Dirichlet(:outlet, 0.0), Wall(:wall), Extrapolated(:top)],
            k     = [Dirichlet(:inlet, k0), Zerogradient(:outlet), Dirichlet(:wall, 0.0), Extrapolated(:top)],
            kl    = [Dirichlet(:inlet, kl0), Zerogradient(:outlet), Dirichlet(:wall, 0.0), Extrapolated(:top)],
            omega = [Dirichlet(:inlet, ω0), Zerogradient(:outlet), OmegaWallFunction(:wall), Extrapolated(:top)],
            nut   = [Dirichlet(:inlet, k0/ω0), Extrapolated(:outlet), Dirichlet(:wall, 0.0), Extrapolated(:top)],
        ))
        schemes = (
            U = Schemes(), p = Schemes(gradient=Gauss), k = Schemes(), kl = Schemes(), y = Schemes(),
            omega = Schemes(gradient=LeastSquares),
        )
        setup = SolverSetup(solver=Bicgstab(), preconditioner=Jacobi(), convergence=1e-8, relax=0.5, rtol=1e-2)
        solvers = (U=setup, p=setup, k=setup, kl=setup, omega=setup,
            y=SolverSetup(solver=Cg(), preconditioner=Jacobi(), convergence=1e-7, rtol=1e-3, relax=0.9))
        config = Configuration(
            solvers=solvers, schemes=schemes, runtime=Runtime(iterations=1, write_interval=-1, time_step=1),
            hardware=hardware, boundaries=BCs)

        p = model.momentum.p
        p_eqn = (-Laplacian{Linear}(FaceScalarField(mesh), p) == -Source(ScalarField(mesh))) → ScalarEquation(p, BCs.p)
        rans, _ = XCALibre.ModelPhysics.initialise(model.turbulence, model, FaceScalarField(mesh), p_eqn, config; region=Region(:main, mesh, Clock(), (;), config))
        @test rans.∇ω isa Grad{LeastSquares}
        @test rans.∇k isa Grad{Gauss}
    end
end

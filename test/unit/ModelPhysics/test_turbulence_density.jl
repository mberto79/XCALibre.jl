using XCALibre
using LinearAlgebra
using Test

# k and ω of an incompressible flow depend on ν only: every term of their equations carries ρ
@testset "turbulence scalars do not depend on the density of an incompressible flow" begin
    mesh = UNV2D_mesh(joinpath(pkgdir(XCALibre, "examples/0_GRIDS"), "flatplate_2D_laminar.unv"), scale=0.001)
    hardware = Hardware(backend=CPU(), workgroup=1024)
    setup(relax) = SolverSetup(solver=Bicgstab(), preconditioner=Jacobi(), convergence=1e-15, relax=relax, rtol=1e-10, atol=1e-16)
    U0, k0, ω0 = [5.0, 0.0, 0.0], 0.05, 250.0
    wall0(v) = [Dirichlet(:inlet, v), Zerogradient(:outlet), Dirichlet(:wall, 0.0), Zerogradient(:top)]
    function solution(turbulence, time, rho)
        model = Physics(time=time, fluid=Fluid{Incompressible}(nu=1e-3, rho=rho), turbulence=turbulence,
            energy=Energy{Isothermal}(), domain=mesh)
        BCs = assign(region=mesh, (
            U = [Dirichlet(:inlet, U0), Zerogradient(:outlet), Wall(:wall, [0.0, 0.0, 0.0]), Zerogradient(:top)],
            p = [Zerogradient(:inlet), Dirichlet(:outlet, 0.0), Wall(:wall), Zerogradient(:top)],
            k = wall0(k0), kl = wall0(0.01), nut = wall0(k0/ω0),
            omega = [Dirichlet(:inlet, ω0), Zerogradient(:outlet), OmegaWallFunction(:wall), Zerogradient(:top)]))
        s = time isa Transient ? Schemes(time=Euler, divergence=Upwind) : Schemes(divergence=Upwind)
        schemes = (U=s, p=s, k=s, kl=s, omega=s, y=Schemes(gradient=Gauss))
        y = SolverSetup(solver=Cg(), preconditioner=Jacobi(), convergence=1e-7, rtol=1e-3, relax=0.9)
        config = Configuration(solvers=(U=setup(0.7), p=setup(0.3), k=setup(0.5), kl=setup(0.5), omega=setup(0.5), y=y),
            schemes=schemes, runtime=Runtime(iterations=5, write_interval=-1, time_step=1e-3), hardware=hardware, boundaries=BCs)
        initialise!(model.momentum.U, U0); initialise!(model.momentum.p, 0.0)
        t = model.turbulence
        initialise!(t.k, k0); initialise!(t.nut, k0/ω0)
        hasproperty(t, :omega) && initialise!(t.omega, ω0)
        hasproperty(t, :kl) && initialise!(t.kl, 0.01)
        redirect_stdout(() -> run!(model, config; progress=false), devnull)
        copy(t.k.values)
    end
    walls = (:wall,)
    for (turbulence, time) ∈ ((RANS{KOmega}(), Steady()), (RANS{KOmegaSST}(walls=walls), Steady()),
            (RANS{KOmegaLKE}(Tu=0.01, walls=walls), Steady()), (LES{KEquation}(), Transient()))
        @testset "$(typeof(turbulence).parameters[1])" begin
            k1, k1000 = solution(turbulence, time, 1.0), solution(turbulence, time, 1000.0)
            @test maximum(abs.(k1000 .- k1)) < 1e-6*maximum(k1)
        end
    end
end

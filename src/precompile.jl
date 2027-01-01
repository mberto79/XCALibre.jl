using PrecompileTools: @setup_workload, @compile_workload
using Logging: with_logger, NullLogger

# tiny SIMPLE, PISO and k-ω runs on the CPU so their methods are cached at install time
@setup_workload begin
    grid = joinpath(@__DIR__, "..", "examples", "0_GRIDS", "quad.unv")
    @compile_workload begin
        with_logger(NullLogger()) do
            redirect_stdout(devnull) do
                mesh = UNV2D_mesh(grid, scale=0.001)
                steady, transient = Steady(iterations=1), Transient(dt=1e-3, iterations=1)
                for (time, turbulence, more...) ∈ ((steady, nothing), (transient, nothing), (steady, KOmega()), (steady, KOmegaSST(), SIMPLEC()))
                    model = Physics(; flow=Incompressible(), material=Newtonian(nu=1e-3), turbulence, domain=mesh)
                    rans, walls = !isnothing(turbulence), turbulence isa KOmegaSST
                    # the BC set of the examples' channel cases (BC types are type parameters)
                    U = [Dirichlet(:inlet, [0.5, 0.0, 0.0]), Extrapolated(:outlet),
                        Wall(:bottom, [0.0, 0.0, 0.0]), Symmetry(:top)]
                    p = [Extrapolated(:inlet), Dirichlet(:outlet, 0.0), Extrapolated(:bottom), Symmetry(:top)]
                    turb(v, out, at_wall) = [Dirichlet(:inlet, v), out(:outlet), walls ? at_wall(:bottom) : Dirichlet(:bottom, v), Symmetry(:top)]
                    boundaries = rans ? (; U, p, k=turb(0.01, Zerogradient, KWallFunction), omega=turb(100.0, Zerogradient, OmegaWallFunction),
                        nut=turb(1e-4, Extrapolated, NutWallFunction)) : (; U, p)
                    settings(s; kw...) = SolverSetup(; solver=s, relax=time isa Steady ? 0.7 : 1.0, rtol=1e-3, kw...)
                    solvers = (U=settings(Bicgstab()), p=settings(Cg(); (walls ? (; preconditioner=Jacobi()) : (;))...))
                    schemes = (U=Schemes(divergence=Upwind()), p=Schemes())
                    initial = (U=[0.5, 0.0, 0.0], p=0.0)
                    if rans
                        solvers = (; solvers..., k=settings(Bicgstab()), omega=settings(Bicgstab()))
                        schemes = (; schemes..., k=Schemes(divergence=Upwind()), omega=Schemes(divergence=Upwind()))
                        initial = (; initial..., k=0.01, omega=100.0, nut=1e-4)
                    end
                    config = Configuration(; (isempty(more) ? (;) : (; algorithm=only(more)))..., solvers, schemes, boundaries, initial)
                    run!(Simulation(model, config; time, output=nothing, workgroup=1024, directory=mktempdir()))
                end
            end
        end
    end
end

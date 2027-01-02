using PrecompileTools: @setup_workload, @compile_workload
using Logging: with_logger, NullLogger

# tiny SIMPLE, PISO and k-ω runs on the CPU so their methods are cached at install time
@setup_workload begin
    grid = joinpath(@__DIR__, "..", "examples", "0_GRIDS", "quad.unv")
    @compile_workload begin
        with_logger(NullLogger()) do
            redirect_stdout(devnull) do
                mesh = UNV2D_mesh(grid, scale=0.001)
                hardware = Hardware(backend=CPU(), workgroup=1024)
                for (time, turbulence) ∈ ((Steady(), RANS{Laminar}()), (Transient(), RANS{Laminar}()),
                        (Steady(), RANS{KOmega}()))
                    model = Physics(time=time, fluid=Fluid{Incompressible}(nu=1e-3),
                        turbulence=turbulence, energy=Energy{Isothermal}(), domain=mesh)
                    rans = turbulence isa RANS{KOmega}
                    # the BC set of the examples' channel cases (BC types are type parameters)
                    U = [Dirichlet(:inlet, [0.5, 0.0, 0.0]), Extrapolated(:outlet),
                        Wall(:bottom, [0.0, 0.0, 0.0]), Symmetry(:top)]
                    p = [Extrapolated(:inlet), Dirichlet(:outlet, 0.0), Extrapolated(:bottom), Symmetry(:top)]
                    turb(v, out) = [Dirichlet(:inlet, v), out(:outlet), Dirichlet(:bottom, v), Symmetry(:top)]
                    bcs = rans ? (; U, p, k=turb(0.01, Zerogradient), omega=turb(100.0, Zerogradient),
                        nut=turb(1e-4, Extrapolated)) : (; U, p)
                    ts = time isa Steady ? SteadyState : Euler
                    settings(s) = SolverSetup(solver=s, preconditioner=Jacobi(), convergence=1e-7,
                        relax=time isa Steady ? 0.7 : 1.0, rtol=1e-3)
                    solvers = (U=settings(Bicgstab()), p=settings(Cg()))
                    schemes = (U=Schemes(time=ts, divergence=Upwind), p=Schemes(time=ts))
                    if rans
                        solvers = (; solvers..., k=settings(Bicgstab()), omega=settings(Bicgstab()))
                        schemes = (; schemes..., k=Schemes(time=ts, divergence=Upwind),
                            omega=Schemes(time=ts, divergence=Upwind))
                    end
                    runtime = Runtime(iterations=1, time_step=time isa Steady ? 1 : 1e-3,
                        write_interval=-1)
                    config = Configuration(solvers=solvers, schemes=schemes, runtime=runtime,
                        hardware=hardware, boundaries=assign(region=mesh, bcs))
                    initialise!(model.momentum.U, [0.5, 0.0, 0.0])
                    initialise!(model.momentum.p, 0.0)
                    if rans
                        initialise!(model.turbulence.k, 0.01)
                        initialise!(model.turbulence.omega, 100.0)
                        initialise!(model.turbulence.nut, 1e-4)
                    end
                    run!(model, config; progress=false)
                end
            end
        end
    end
end

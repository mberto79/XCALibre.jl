# Stops on 2 ranks: a STOP file, a wall-time limit and an interrupt on one rank end every rank
# at the same iteration
using XCALibre, PETSc, MPI, Test
using XCALibre.Driver: _interrupt!

MPI.Init()
comm = MPI.COMM_WORLD
rank = MPI.Comm_rank(comm)

gmesh = rank == 0 ? UNV2D_mesh(joinpath(pkgdir(XCALibre, "examples/0_GRIDS"), "laplace_2d_mesh.unv")) : nothing
dm = distribute(gmesh; comm=comm)

function stops_case(; runtime_kw...)
    model = Physics(time=Transient(), solid=Solid{Uniform}(k=10.0, cp=500.0, rho=8000.0),
        energy=Energy{Conduction}(), domain=dm)
    bcs = assign(region=dm, (T=[Dirichlet(:left_wall, 10.0), Zerogradient(:right_wall),
        Dirichlet(:bottom_wall, 20.0), Zerogradient(:upper_wall)],))
    solvers = SolverSetup(solver=Cg(), preconditioner=Jacobi(), convergence=1e-8, relax=1.0, rtol=1e-4, atol=1e-10)
    runtime = Runtime(; iterations=50, write_interval=-1, time_step=0.1, runtime_kw...)
    Simulation(model, Configuration(solvers=solvers, schemes=Schemes(time=Euler, laplacian=Linear),
        runtime=runtime, hardware=Hardware(backend=CPU(), workgroup=64), boundaries=bcs))
end

same_everywhere(x) = allequal(MPI.Allgather(x, comm))
dir = MPI.bcast(rank == 0 ? mktempdir() : "", comm; root=0)

cd(dir) do
    @testset "stops on $(MPI.Comm_size(comm)) ranks" begin
        sim = start_run!(stops_case())
        step!(sim)
        rank == 0 && touch("STOP")
        MPI.Barrier(comm)
        step!(sim)
        finish!(sim)
        @test sim.status === :stopped && sim.clock.step == 2
        @test same_everywhere(sim.clock.step) && !isfile("STOP")

        sim = run!(stops_case(stop_at=WallTime(seconds=0)))
        @test sim.status === :stopped && same_everywhere(sim.clock.step)

        sim = start_run!(stops_case())
        step!(sim)
        rank == 1 && _interrupt!(sim)
        step!(sim)
        finish!(sim)
        @test sim.status === :interrupted && sim.clock.step == 2 && same_everywhere(sim.clock.step)
    end
end

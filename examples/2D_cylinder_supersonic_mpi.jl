# Distributed (MPI) steady Mach 1.5 laminar cylinder with the explicit density-based solver and
# local time stepping; prints the density residual and the drag history. Needs XCALibre, PETSc, MPI.
# Run: mpiexecjl -n 4 julia --project=<env> examples/2D_cylinder_supersonic_mpi.jl
using XCALibre, PETSc, MPI

# every rank makes this identical call: rank 0 reads and partitions, the others receive
mesh_dist = distribute() do
    UNV2D_mesh(joinpath(pkgdir(XCALibre, "examples/0_GRIDS"), "cylinder_d10mm_5mm.unv"), scale=0.001)
end


gamma = 1.4; cp = 1005.0; Pr = 0.7; nu = 1e-5
T_inf = 300.0; p_inf = 101325.0
U_inf = 1.5 * sqrt(gamma * cp * (1.0 - 1.0/gamma) * T_inf)
velocity = [U_inf, 0.0, 0.0]

model = Physics(
    time = Transient(),
    flow = Compressible(), material = IdealGas(nu=nu, cp=cp, gamma=gamma, kappa = PrandtlNumber(Pr)),
    energy = TotalEnergy(),
    domain = mesh_dist)

BCs = (
    U = [Dirichlet(:inlet, velocity), Zerogradient(:outlet),
         Wall(:cylinder, [0.0, 0.0, 0.0]), Slip(:top), Slip(:bottom)],
    p = [Dirichlet(:inlet, p_inf), Zerogradient(:outlet), Zerogradient(:cylinder),
         Zerogradient(:top), Zerogradient(:bottom)],
    T = [Dirichlet(:inlet, T_inf), Zerogradient(:outlet), Zerogradient(:cylinder),
         Zerogradient(:top), Zerogradient(:bottom)])

schemes = (
    U = Schemes(gradient=Gauss()), p = Schemes(gradient=Gauss()), T = Schemes(gradient=Gauss()))
runtime = Runtime(iterations=2000,
    dt=LocalTimeStepping(max_courant=0.5, start_courant=0.1, ramp=200))
config = Configuration(solvers=(rho=(convergence=1e-15,),), schemes=schemes, boundaries=BCs, initial = (U = velocity, p = p_inf, T = T_inf), algorithm = Godunov(flux = HLLC(), time_stepping = RK2(), reconstruction = MUSCL(VanLeer())))


# residuals and forces are reduced over the ranks, so every rank holds the same values
sim = run!(Simulation(model, config; runtime = runtime, output = nothing, workgroup = 64, progress = false,
    monitors = (Forces(:cylinder; every = Iterations(500)),)))

if is_root()
    println("density residual at iterations 500/1000/2000: ", round.(sim.log.rho.initial_residual[[500, 1000, 2000]], sigdigits=3))
    for line in Iterators.drop(eachline("postProcessing/forces_cylinder.csv"), 1)
        t, Fpx = parse.(Float64, split(line, ',')[1:2])
        println("time $t: x pressure force on the cylinder ", round(Fpx, sigdigits=6))
    end
end

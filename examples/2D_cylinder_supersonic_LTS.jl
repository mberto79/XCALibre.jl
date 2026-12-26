# Steady Mach 1.5 inviscid cylinder, explicit density-based solver: global time step
# against local (per-cell) time stepping, with RK2 and RK3. Prints the density residual.
using XCALibre

grids_dir = pkgdir(XCALibre, "examples/0_GRIDS")
mesh = UNV2D_mesh(joinpath(grids_dir, "cylinder_d10mm_5mm.unv"), scale=0.001)

backend = CPU(); workgroup = AutoTune()
mesh_dev = adapt(backend, mesh)

gamma = 1.4; cp = 1005.0; Pr = 0.7; nu = 1e-5
T_inf = 300.0; p_inf = 101325.0
R_gas = cp * (1.0 - 1.0/gamma)
U_inf = 1.5 * sqrt(gamma * R_gas * T_inf)
velocity = [U_inf, 0.0, 0.0]

function run_case(time; pseudo_time=nothing)
    model = Physics(
        flow = Compressible(), material = IdealGas(nu=nu, cp=cp, gamma=gamma, kappa = PrandtlNumber(Pr)),
        energy = TotalEnergy(),
        domain = mesh_dev)
    BCs = (
        U = [Dirichlet(:inlet, velocity), Zerogradient(:outlet),
             Slip(:cylinder), Slip(:top), Slip(:bottom)],
        p = [Dirichlet(:inlet, p_inf), Zerogradient(:outlet), Zerogradient(:cylinder),
             Zerogradient(:top), Zerogradient(:bottom)],
        T = [Dirichlet(:inlet, T_inf), Zerogradient(:outlet), Zerogradient(:cylinder),
             Zerogradient(:top), Zerogradient(:bottom)])
    schemes = (
        U = Schemes(gradient=Gauss()), p = Schemes(gradient=Gauss()), T = Schemes(gradient=Gauss()))
    config = Configuration(schemes=schemes, boundaries=BCs, initial = (U = velocity, p = p_inf, T = T_inf), algorithm = Godunov(flux = HLLC(), reconstruction = MUSCL(VanLeer()), pseudo_time = pseudo_time))
    return run!(Simulation(model, config; time = time, output = nothing, workgroup = workgroup, overwrite = true, progress = false))
end

iterations = 4000
dt = Adaptive(initial=1e-7, max_courant=0.5)
steady = Steady(iterations=iterations, stop_when=nothing)
cases = [
    "global dt, FEuler, CFL 0.5" => (; time=Transient(FEuler(); dt, iterations)),
    "global dt, RK2, CFL 0.5"    => (; time=Transient(RK2(); dt, iterations)),
    "LTS, RK2, CFL 0.5"          => (; time=steady, pseudo_time=LocalTimeStepping(RK2(); max_courant=0.5, start_courant=0.1, ramp=200)),
    "LTS, RK3, CFL 1.0"          => (; time=steady, pseudo_time=LocalTimeStepping(RK3(); max_courant=1.0, start_courant=0.1, ramp=200)),
]
for (name, (; time, kw...)) in cases
    t = @elapsed res = run_case(time; kw...)
    println(rpad(name, 30), " density residual at iterations 500/1000/2000/4000: ",
            round.(res.log.rho.initial_residual[[500, 1000, 2000, 4000]], sigdigits=3),
            "   wall time ", round(t, digits=1), " s")
end

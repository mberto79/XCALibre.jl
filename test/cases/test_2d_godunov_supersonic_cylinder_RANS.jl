using XCALibre

# RANS turbulence models in the density-based (Godunov) solver: k-omega SST with wall
# functions on a Mach 1.2 cylinder, a few iterations. Checks that the model initialises
# (it needs an equation template) and that the fields stay finite with positive nut.

grids_dir = pkgdir(XCALibre, "examples/0_GRIDS")
mesh = UNV2D_mesh(joinpath(grids_dir, "cylinder_d10mm_5mm.unv"), scale=0.001)
@test typeof(mesh) <: Mesh2

backend  = CPU()
mesh_dev = adapt(backend, mesh)

gamma = 1.4
cp    = 1005.0
Pr    = 0.7
nu    = 1e-5
T_inf = 300.0
p_inf = 101325.0
R_gas = cp * (1.0 - 1.0/gamma)
U_inf = 1.2 * sqrt(gamma * R_gas * T_inf)
velocity = [U_inf, 0.0, 0.0]
noflow   = [0.0, 0.0, 0.0]
k_inf    = 1.5 * (0.01 * U_inf)^2
ω_inf    = 1000.0

model = Physics(
    time       = Transient(),
    flow = Compressible(), material = IdealGas(nu=nu, cp=cp, gamma=gamma, kappa = PrandtlNumber(Pr)),
    turbulence = KOmegaSST(),
    energy     = TotalEnergy(),
    domain     = mesh_dev
)

BCs = (
        U = [
            Dirichlet(:inlet, velocity),
            Zerogradient(:outlet),
            Wall(:cylinder, noflow),
            Slip(:top),
            Slip(:bottom)
        ],
        p = [
            Dirichlet(:inlet, p_inf),
            Zerogradient(:outlet),
            Zerogradient(:cylinder),
            Zerogradient(:top),
            Zerogradient(:bottom)
        ],
        T = [
            Dirichlet(:inlet, T_inf),
            Zerogradient(:outlet),
            Zerogradient(:cylinder),
            Zerogradient(:top),
            Zerogradient(:bottom)
        ],
        k = [
            Dirichlet(:inlet, k_inf),
            Zerogradient(:outlet),
            Dirichlet(:cylinder, 0.0),
            Zerogradient(:top),
            Zerogradient(:bottom)
        ],
        omega = [
            Dirichlet(:inlet, ω_inf),
            Zerogradient(:outlet),
            OmegaWallFunction(:cylinder),
            Zerogradient(:top),
            Zerogradient(:bottom)
        ],
        nut = [
            Extrapolated(:inlet),
            Extrapolated(:outlet),
            NutWallFunction(:cylinder),
            Zerogradient(:top),
            Zerogradient(:bottom)
        ]
    )

config = Configuration(
    solvers   = (
        rho   = (convergence = 1e-15,),
        k     = SolverSetup(solver=Bicgstab(), preconditioner=Jacobi(), convergence=1e-7, relax=1.0, rtol=1e-2),
        omega = SolverSetup(solver=Bicgstab(), preconditioner=Jacobi(), convergence=1e-7, relax=1.0, rtol=1e-2),
    ),
    schemes   = (
        U = Schemes(gradient=Gauss()),
        p = Schemes(gradient=Gauss()),
        T = Schemes(gradient=Gauss()),
        k = Schemes(),
        omega = Schemes(),
    ),
    boundaries = BCs, initial = (U = velocity, p = p_inf, T = T_inf, k = k_inf, omega = ω_inf, nut = k_inf/ω_inf), algorithm = Godunov(flux = HLLC(), time_stepping = FEuler())
)

GC.gc(true)

sim = run!(Simulation(model, config; runtime = Runtime(iterations=20, dt=1e-7), output = nothing, workgroup = AutoTune(), progress = false))

@test all(isfinite, sim.log.rho.initial_residual)
@test all(isfinite, sim[:U].x.values)
@test all(isfinite, sim[:p].values)
@test all(isfinite, sim[:T].values)
@test all(isfinite, sim[:k].values)
@test all(isfinite, sim[:omega].values)
@test all(isfinite, sim[:nut].values)
@test all(>(0), sim[:nut].values)

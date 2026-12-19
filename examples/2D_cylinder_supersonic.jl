using XCALibre
using CUDA   # uncomment for NVIDIA GPU
# using AMDGPU # uncomment for AMD GPU

grids_dir = pkgdir(XCALibre, "examples/0_GRIDS")
mesh_file = joinpath(grids_dir, "cylinder_d10mm_5mm.unv")
mesh = UNV2D_mesh(mesh_file, scale=0.001)

backend = CPU(); workgroup = AutoTune()
# backend = CUDABackend(); workgroup = 32

mesh_dev = adapt(backend, mesh)

# Freestream conditions at M=1.5
gamma = 1.4
cp    = 1005.0       # J/(kg·K)
Pr    = 0.7
nu    = 1e-5      # kinematic viscosity (inviscid here, but required by fluid model)
T_inf = 300.0        # K
p_inf = 101325.0     # Pa
R_gas = cp * (1.0 - 1.0/gamma)   # ≈ 287 J/(kg·K)
a_inf = sqrt(gamma * R_gas * T_inf)  # ≈ 347 m/s
Mach  = 1.2
U_inf = Mach * a_inf              # ≈ 521 m/s

velocity = [U_inf, 0.0, 0.0]
noflow   = [0.0,   0.0, 0.0]

model = Physics(
    time      = Transient(),
    flow = Compressible(), material = IdealGas(nu=nu, cp=cp, gamma=gamma, kappa = PrandtlNumber(Pr)),
    # turbulence = RANS{Laminar}(),
    turbulence = Smagorinsky(),
    energy    = TotalEnergy(),
    domain    = mesh_dev
)

BCs = (
        U = [
            Dirichlet(:inlet,    velocity),
            Zerogradient(:outlet),
            # Wall(:cylinder, noflow),
            Dirichlet(:cylinder, noflow),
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
            # Dirichlet(:cylinder, 400.0),   # isothermal wall at 400 K
            Zerogradient(:cylinder),          # adiabatic wall
            Zerogradient(:top),
            Zerogradient(:bottom)
        ],
        nut = [
            Extrapolated(:inlet),
            Extrapolated(:outlet),
            # Dirichlet(:cylinder, 0.0),
            Zerogradient(:cylinder),
            # NutMixingLengthWallFunction(:cylinder),
            Symmetry(:top),
            Symmetry(:bottom)
        ]
    )

# Density-based solver only needs convergence criterion (no linear solver config)
solvers = (
    rho = (convergence = 1e-15,),
)

# gradient schemes for the viscous flux gradients
schemes = (
    U             = Schemes(gradient=Gauss()),
    p             = Schemes(gradient=Gauss()),
    T             = Schemes(gradient=Gauss()),
)

runtime = Runtime(
    iterations     = 10000,
    dt      = Adaptive(initial=1e-7, max_courant=0.5)
)

config = Configuration(
    solvers=solvers, schemes=schemes, boundaries=BCs, initial = (U = velocity, p = p_inf, T = T_inf),
    # flux: HLLC() or Rusanov(); time_stepping: FEuler() or RK2(); reconstruction: Upwind(), MUSCL{VanLeer}(), MUSCL{MinMod}(), MUSCL{Superbee}()
    algorithm = Godunov(flux = HLLC(), time_stepping = FEuler(), reconstruction = MUSCL{VanLeer}())
)

GC.gc(true)


sim = run!(Simulation(model, config; runtime = runtime, output = Output(every = Iterations(100)), workgroup = workgroup))

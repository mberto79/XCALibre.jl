# Air blows over a film of water that runs along the heated floor of a channel: the air is turbulent (RANS), the film a region of its
# own on the floor of its mesh
using XCALibre
# using CUDA # Run this if using NVIDIA GPU

backend = CPU() # CUDABackend()

mesh = UNV3D_mesh(joinpath(pkgdir(XCALibre, "examples/0_GRIDS"), "3d_streamtube_1.0x0.1x0.1_0.08mm.unv"))
floor = surface_mesh(mesh, :bottom) # its patches: those the floor meets

setup(solver, relax=1.0) = SolverSetup(; solver, preconditioner=Jacobi(), relax, rtol=1e-3)
upwind = Schemes(divergence=Upwind())

# NEW SECTION: the air

wind, T_air = [10.0, 0.0, 0.0], 300.0
nu, k_in, omega_in = 1.5e-5, 0.15, 100.0

air = Physics(
    flow = Incompressible(),
    material = Newtonian(nu=nu, rho=1.2, cp=1005.0, kappa=0.026),
    turbulence = KOmega(),
    energy = SensibleEnthalpy(Tref=T_air),
    domain = adapt(backend, mesh)
)
walls = [:top, :side1, :side2]
air_numerics = Configuration(
    algorithm = PISO(),
    schemes = (default=upwind, p=Schemes()),
    solvers = (p=setup(Cg()), default=setup(Bicgstab())),
    boundaries = ( # none for `U` and `T` on :bottom, which the film gives; the turbulence sees a wall there
        U = [Dirichlet(:inlet, wind); Extrapolated(:outlet); Wall.(walls)],
        p = [Zerogradient(:inlet); Dirichlet(:outlet, 0.0); Zerogradient.([walls; :bottom])],
        T = [Dirichlet(:inlet, T_air); Extrapolated(:outlet); Zerogradient.(walls)],
        k = [Dirichlet(:inlet, k_in); Extrapolated(:outlet); KWallFunction.([walls; :bottom])],
        omega = [Dirichlet(:inlet, omega_in); Extrapolated(:outlet); OmegaWallFunction.([walls; :bottom])],
        nut = [Extrapolated(:inlet); Extrapolated(:outlet); NutWallFunction.([walls; :bottom])]
    ),
    initial = (U=wind, p=0.0, T=T_air, k=k_in, omega=omega_in, nut=k_in/omega_in)
)

# NEW SECTION: the film

h_in, U_in = 5e-4, [0.1, 0.0, 0.0]
water = Physics(
    flow = EFM(sigma=0.0, beta=0, theta_m=0, gravity=(0.0, 0.0, -9.81)),
    material = Newtonian(nu=1e-6, rho=1000.0, cp=4180.0, kappa=0.6),
    turbulence = FilmTurbulence(),
    energy = FilmEnergy(q_wall=5e3), # W/m² from the floor
    domain = adapt(backend, floor)
)
water_numerics = Configuration(
    schemes = (default=upwind,),
    solvers = (default=setup(Bicgstab()),),
    boundaries = (
        U = [Dirichlet(:inlet, U_in), Extrapolated(:outlet), Wall(:side1), Wall(:side2)],
        h = [Dirichlet(:inlet, h_in), Extrapolated(:outlet), Wall(:side1), Wall(:side2)],
        T = [Dirichlet(:inlet, T_air), Extrapolated(:outlet), Zerogradient(:side1), Zerogradient(:side2)]
    ),
    initial = (U=U_in, h=h_in, T=T_air)
)

# NEW SECTION: together

sim = Simulation(
    regions = (air=(air, air_numerics), film=(water, water_numerics)),
    interfaces = (surface=Interface(:air => :bottom, :film; law=FilmSurface()),),
    time = Transient(dt=Adaptive(initial=1e-4, max_courant=1.0), end_time=20.0),
    monitors = [InterfaceBalance(:surface)]
)
run!(sim)

outlet(name) = surface_average(sim, name, :film => :outlet)
println("film at the outlet: ", outlet(:h)*1e3, " mm, ", outlet(:T), " K")

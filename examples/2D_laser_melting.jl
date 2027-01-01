# A laser melts and evaporates the surface of a steel plate under argon: rays traced on the surface, melting, recoil
using XCALibre
# using CUDA # Run this if using NVIDIA GPU
include("laser_ray_tracer.jl")

backend = CPU() # CUDABackend()

# NEW SECTION: a plate 0.4 mm thick with 0.2 mm of gas above

points = [Point(0.0, 0.0, 0.0), Point(1e-3, 0.0, 0.0), Point(0.0, 6e-4, 0.0), Point(1e-3, 6e-4, 0.0)]
edges = [line!(points, 1, 2, 100), line!(points, 3, 4, 100), line!(points, 1, 3, 60), line!(points, 2, 4, 60)]
patches = [Patch(:left, [3]), Patch(:right, [4]), Patch(:bottom, [1]), Patch(:top, [2])]
mesh = generate!(MeshBuilder2D(points, edges, patches, [quad(edges, [1, 2, 3, 4])]))
mesh_dev = adapt(backend, XCALibre.UNV2.update_mesh_format(mesh, Int64, Float64))

# NEW SECTION: the physics

steel = Newtonian(rho=7000.0, mu=6e-3, cp=Polynomial(:T, (500.0, 0.15)), kappa=Tabulated(:T, [300.0, 1700.0], [15.0, 35.0]),
    melting=Melting(T_solidus=1650.0, T_liquidus=1700.0, L=2.7e5))
argon = Newtonian(rho=1.6, mu=2.2e-5, cp=520.0, kappa=0.018)

model = Physics(
    time = Transient(),
    flow = VOF(gravity=(0.0, -9.81, 0.0)),
    material = TwoPhaseMixture(; sigma=1.8, steel, argon),
    energy = SensibleEnthalpy(Tref=300.0),
    sources = (U=MushyZoneDarcy(C=1e8),),
    models = (
        LaserRayTracer(power=1.2e6, spot_radius=6e-5, position=t -> (3.5e-4 + 0.5t, 6e-4, 0.0), direction=(0, -1, 0), absorptivity=0.35),
        Evaporation(:steel; T_boiling=3100.0, L=6.1e6, molar_mass=0.056)
    ),
    domain = mesh_dev
)

# NEW SECTION: the numerics

linear(solver) = SolverSetup(; solver, preconditioner=Jacobi(), convergence=1e-9, relax=1.0, rtol=1e-3, atol=1e-10)
walls = (:left, :right, :bottom)
config = Configuration(
    algorithm = VOFPISO(),
    schemes = (U=Schemes(divergence=Upwind()), p=Schemes(), p_rgh=Schemes(), alpha=Schemes(), T=Schemes(divergence=Upwind())),
    solvers = (U=linear(Bicgstab()), p_rgh=linear(Cg()), alpha=linear(Bicgstab()), T=linear(Bicgstab())),
    boundaries = (
        U = [Wall.(walls, Ref([0.0, 0.0, 0.0]))..., Zerogradient(:top)],
        p_rgh = [Zerogradient.(walls)..., Dirichlet(:top, 0.0)],
        alpha = [Zerogradient.(walls)..., Zerogradient(:top)],
        T = [Zerogradient(:left), Zerogradient(:right), Dirichlet(:bottom, 300.0), Zerogradient(:top)]
    ),
    initial = (U=[0.0, 0.0, 0.0], p=0.0, alpha=x -> x[2] < 4e-4 ? 1.0 : 0.0, T=300.0)
)

sim = Simulation(model, config;
    runtime = Runtime(end_time=6e-4, dt=Adaptive(initial=1e-8, max_courant=0.3, max_alpha_courant=0.2), outer_loops=2, report=Iterations(200)),
    output = Output(every=TimeInterval(5e-5)))
run!(sim)

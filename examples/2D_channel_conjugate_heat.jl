# Air between a symmetry plane and a steel plate heated from below: the two regions exchange heat at the plate's surface
using XCALibre
# using CUDA # Run this if using NVIDIA GPU

backend = CPU() # CUDABackend()

# a rectangle of nx x ny cells with the patches `left`, `right`, `bottom` and `top`
function rectangle((x0, x1), (y0, y1), nx, ny)
    points = [Point(x0, y0, 0.0), Point(x1, y0, 0.0), Point(x0, y1, 0.0), Point(x1, y1, 0.0)]
    edges = [line!(points, 1, 2, nx), line!(points, 3, 4, nx), line!(points, 1, 3, ny), line!(points, 2, 4, ny)]
    patches = [Patch(:left, [3]), Patch(:right, [4]), Patch(:bottom, [1]), Patch(:top, [2])]
    mesh = generate!(MeshBuilder2D(points, edges, patches, [quad(edges, [1, 2, 3, 4])]))
    adapt(backend, XCALibre.UNV2.update_mesh_format(mesh, Int64, Float64))
end

# NEW SECTION: the air

velocity = [1.0, 0.0, 0.0]
setup(solver, relax) = SolverSetup(; solver, preconditioner=Jacobi(), convergence=1e-6, relax, rtol=1e-2)

air = Physics(
    time = Steady(),
    flow = WeaklyCompressible(),
    material = IdealGas(nu=1.5e-5, cp=1005.0, gamma=1.4, kappa=PrandtlNumber(0.7)),
    energy = SensibleEnthalpy(Tref=288.15),
    domain = rectangle((0.0, 0.1), (0.0, 0.01), 100, 30)
)
air_numerics = Configuration(
    schemes = (rho=Schemes(), U=Schemes(divergence=Upwind()), p=Schemes(), he=Schemes(divergence=Upwind())),
    solvers = (U=setup(Bicgstab(), 0.7), p=setup(Cg(), 0.3), he=setup(Bicgstab(), 0.7)),
    boundaries = ( # none for `he` on :bottom, which is an interface
        U = [Dirichlet(:left, velocity), Extrapolated(:right), Wall(:bottom, [0.0, 0.0, 0.0]), Symmetry(:top)],
        p = [Extrapolated(:left), Dirichlet(:right, 1e5), Wall(:bottom), Symmetry(:top)],
        he = [FixedTemperature(:left, 300.0), Extrapolated(:right), Symmetry(:top)]
    ),
    initial = (U=velocity, p=1e5, T=300.0, rho=1e5/(287*300))
)

# NEW SECTION: the plate

plate = Physics(
    time = Steady(),
    material = ConductingSolid(rho=7850.0, cp=480.0, kappa=16.0),
    energy = Conduction(),
    domain = rectangle((0.0, 0.1), (-0.005, 0.0), 100, 10)
)
plate_numerics = Configuration(
    schemes = (T=Schemes(),),
    solvers = (T=setup(Cg(), 1.0),),
    boundaries = (T=[Zerogradient(:left), Zerogradient(:right), Dirichlet(:bottom, 350.0)],),
    initial = (T=350.0,)
)

# NEW SECTION: the two together

sim = Simulation(
    regions = (air = (air, air_numerics), plate = (plate, plate_numerics)),
    interfaces = (surface = Interface(:air => :bottom, :plate => :top; law=ConjugateHeat()),),
    runtime = Runtime(iterations=2000),
    output = Output(every=Iterations(1000)),
    monitors = [InterfaceBalance(:surface), :plate => FieldMinMax(:T)],
    overwrite = true
)
run!(sim)

T_air, T_plate = sim[:air => :T], sim[:plate => :T]
sim.log.surface.imbalance[end] # of the heat leaving the plate and that entering the air

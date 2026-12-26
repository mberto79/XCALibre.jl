using XCALibre

grids_dir = pkgdir(XCALibre, "examples/0_GRIDS")
grid = "OF_T3A/polyMesh"
mesh_file = joinpath(grids_dir, grid)
mesh = FOAM3D_mesh(mesh_file, scale=1)

# backend = CUDABackend(); workgroup = 32
backend = CPU(); workgroup = 1024

mesh_dev = adapt(backend, mesh)

velocity = [5.4, 0.0, 0.0]
nu = 1.5e-5
k_inlet = 0.047633
ω_inlet = 264.63/0.09
nut_inlet = k_inlet/ω_inlet

model = Physics(
    flow = Incompressible(), material = Newtonian(nu = nu),
    turbulence = KOmegaSST(),
    # turbulence = KOmega(),
    domain = mesh_dev
    )

BCs = (
        U = [
            Dirichlet(:inlet, velocity),
            Zerogradient(:outlet),
            Wall(:plate, [0.0, 0.0, 0.0]),
            Zerogradient(:top),
            Symmetry(:above),
            Empty(:defaultFaces),
        ],
        p = [
            Zerogradient(:inlet),
            Dirichlet(:outlet, 0.0),
            Wall(:plate),
            Zerogradient(:top),
            Symmetry(:above),
            Empty(:defaultFaces),
        ],
        k = [
            Dirichlet(:inlet, k_inlet),
            Zerogradient(:outlet),
            Dirichlet(:plate, 0.0),
            Zerogradient(:top),
            Symmetry(:above),
            Empty(:defaultFaces),
        ],
        omega = [
            Dirichlet(:inlet, ω_inlet),
            Zerogradient(:outlet),
            OmegaWallFunction(:plate),
            Zerogradient(:top),
            Symmetry(:above),
            Empty(:defaultFaces),
        ],
        nut = [
            Dirichlet(:inlet, k_inlet/ω_inlet),
            Extrapolated(:outlet),
            Dirichlet(:plate, 0.0), 
            Zerogradient(:top),
            Symmetry(:above),
            Empty(:defaultFaces),
        ]
    )

schemes = (
    U = Schemes(divergence=LUST()),
    p = Schemes(),
    T = Schemes(divergence=LUST()),
    k = Schemes(divergence=LUST()),
    omega = Schemes(divergence=LUST())
)


solvers = (
    U = SolverSetup(
        relax       = 0.7,
        rtol = 1e-1
    ),
    p = SolverSetup(
        relax       = 0.3,
        rtol = 1e-1
    ),
    T = SolverSetup(
        solver      = Bicgstab(),
        relax       = 0.3,
        rtol = 1e-2,
    ),
    k = SolverSetup(
        relax       = 0.6,
        rtol = 1e-1
    ),
    omega = SolverSetup(
        relax       = 0.6,
        rtol = 1e-1
    )
)

time = Steady(iterations=5000, stop_when=Converged(1e-8))

config = Configuration(
    solvers=solvers, schemes=schemes, boundaries=BCs, initial = (U = velocity, p = 0.0, k = k_inlet, omega = ω_inlet, nut = k_inlet/ω_inlet))

GC.gc()


sim = run!(Simulation(model, config; time = time, output = Output(every = Iterations(100), format = OpenFOAM()), workgroup = workgroup)) # 9.39k allocs

using Plots
plot(; yscale=:log10, xlabel="iteration", ylabel="residual")
for (name, r) ∈ (("Ux", sim.log.Ux), ("Uy", sim.log.Uy), ("p", sim.log.p), ("k", sim.log.k), ("omega", sim.log.omega))
    plot!(r.initial_residual, label=name)
end
plot!()

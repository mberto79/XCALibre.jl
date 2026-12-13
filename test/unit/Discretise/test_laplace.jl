using XCALibre
using Accessors
using KernelAbstractions

grids_dir = pkgdir(XCALibre, "examples/0_GRIDS")

# grid = "finer_mesh_laplace.unv"
grid = "laplace_unit_3by3.unv"
# grid = "laplace_unit_5by5.unv"

mesh_file = joinpath(grids_dir, grid)

mesh = UNV2D_mesh(mesh_file)


# backend = CPU(); workgroup = 1024; activate_multithread(backend)
backend = CPU(); workgroup = 1024

hardware = Hardware(backend=backend, workgroup=workgroup)

mesh_dev = adapt(backend, mesh)


model = Physics(
    time = Steady(),
    solid = Solid{Uniform}(k=1.0),
    energy = Energy{Conduction}(),
    domain = mesh_dev
    )

BCs = assign(
    region = mesh_dev,
    (
        T = [     
            Dirichlet(:left_wall, 50.0),
            Zerogradient(:right_wall),
            Dirichlet(:bottom_wall, 10.0),
            Zerogradient(:upper_wall)
        ],
    )
)

solvers = SolverSetup(
    solver      = Cg(), # Bicgstab(), Gmres()
    preconditioner = Jacobi(), # Jacobi(), #NormDiagonal(), # DILU()
    convergence = 1e-8,
    relax       = 0.8,
    rtol = 1e-4,
    atol = 1e-5
)

schemes = Schemes(laplacian = Linear)

iterations=10

runtime = Runtime(
    iterations=iterations, write_interval=1, time_step=1)

config = Configuration(
    solvers=solvers, schemes=schemes, runtime=runtime, hardware=hardware, boundaries=BCs)



source_field = ScalarField(mesh) #0.0 field
initialise!(model.energy.T, 15)


 @info "Defining models..."
    T_eqn = Equation(
        Time(model.solid.rhocp, model.energy.T) - Laplacian(model.solid.rDf, model.energy.T)
        == -Source(source_field);
        name=:T, mesh, bcs=config.boundaries.T, schemes, solver=solvers, runtime, relaxation=Explicit())


# The part that was previously inside the solver

output=VTK()
outputWriter = initialise_writer(output, model.domain) 
interpolate!(model.energy.Tf, model.energy.T, config)

@info "Allocating working memory..."

n_cells = length(mesh.cells)
TF = _get_float(mesh)
prev = KernelAbstractions.zeros(backend, TF, n_cells) 
R_T = ones(TF, iterations)

# Initial calculations
time = zero(TF) # assuming time=0

XCALibre.Solvers.LAPLACE(
    model, T_eqn, config;
    output=output, pref=nothing, ncorrectors=0, inner_loops=0,
    outputWriter, R_T, time
)

solution_A_matrix = T_eqn.eqn.equation.A.parent
solution_b_vector = T_eqn.eqn.equation.b

expected_A_matrix = [
     4.0  -1.0   0.0  -1.0   0.0   0.0   0.0   0.0   0.0;
    -1.0   5.0  -1.0   0.0  -1.0   0.0   0.0   0.0   0.0;
     0.0  -1.0   6.0   0.0   0.0  -1.0   0.0   0.0   0.0;
    -1.0   0.0   0.0   3.0  -1.0   0.0  -1.0   0.0   0.0;
     0.0  -1.0   0.0  -1.0   4.0  -1.0   0.0  -1.0   0.0;
     0.0   0.0  -1.0   0.0  -1.0   5.0   0.0   0.0  -1.0;
     0.0   0.0   0.0  -1.0   0.0   0.0   2.0  -1.0   0.0;
     0.0   0.0   0.0   0.0  -1.0   0.0  -1.0   3.0  -1.0;
     0.0   0.0   0.0   0.0   0.0  -1.0   0.0  -1.0   4.0
]

expected_b_vector = [100.0, 100.0, 120.0, 0.0, 0.0, 20.0, 0.0, 0.0, 20.0]

@test solution_A_matrix ≈ expected_A_matrix atol=0.1
@test solution_b_vector ≈ expected_b_vector

R = zeros(2)
Dx = zeros(2)
rowptr = [1, 3, 5]
colval = [1, 2, 1, 2]
nzval = [4.0, -1.0, 2.0, 3.0]
x = [1.0, 2.0]
b = [3.0, 7.0]
kernel! = XCALibre.Solve._scaled_residual!(CPU(), 2)
kernel!(R, Dx, rowptr, colval, nzval, x, b; ndrange=2)
KernelAbstractions.synchronize(CPU())

@test R == [1.0, 1.0] && Dx == [4.0, 6.0] && sum(R) / sum(Dx) ≈ 0.2

# one pass for the outer residual and the Krylov stop norm: R holds b - Ax, then D⁻¹(b - Ax)
fill!(R, 0.0); fill!(Dx, 0.0)
XCALibre.Solve._signed_residual!(CPU(), 2)(R, Dx, rowptr, colval, nzval, x, b; ndrange=2)
KernelAbstractions.synchronize(CPU())
@test R == [1.0, -1.0] && Dx == [4.0, 6.0] && sum(abs, R) / sum(Dx) ≈ 0.2

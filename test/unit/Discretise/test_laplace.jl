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
    T_eqn = (
        Time{schemes.time}(model.solid.rhocp, model.energy.T) #0.0 by default
        - Laplacian{schemes.laplacian}(model.solid.rDf, model.energy.T)
        ==
        - Source(source_field)
    ) → ScalarEquation(model.energy.T, config.boundaries.T)


@info "Initialising preconditioners..."

@reset T_eqn.preconditioner = set_preconditioner(solvers.preconditioner, T_eqn)

@info "Pre-allocating solvers..."

@reset T_eqn.solver = _workspace(solvers.solver, _b(T_eqn))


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

solution_A_matrix = T_eqn.equation.A.parent
solution_b_vector = T_eqn.equation.b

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

# Two faces between the same two cells both count in the matrix. Three unit cells in a row, the edge between the
# first two cut at mid height: the solution is that of the uncut row.
shared_faces_mesh() = begin
    U2 = XCALibre.UNV2
    points = [U2.Point(SVector{3,Float64}(x, y, 0)) for (x, y) ∈
        ((0, 0), (1, 0), (2, 0), (3, 0), (0, 1), (1, 1), (2, 1), (3, 1), (1, 0.5))]
    nodes = [[5, 1], [4, 8], [1, 2], [2, 3], [3, 4], [6, 5], [7, 6], [8, 7],
        [1, 2, 9, 6, 5], [2, 3, 7, 6, 9], [3, 4, 8, 7]]
    elements = [U2.Element(Int32(k), Int32(length(n)), Int32.(n)) for (k, n) ∈ enumerate(nodes)]
    patches = [U2.BoundaryLoader(name, Int32(k), Int32.(ids)) for (k, (name, ids)) ∈
        enumerate(("left" => [1], "right" => [2], "sides" => 3:8))]
    nb = U2.total_boundary_faces(patches)
    cells, faces, mesh_nodes, bounds = U2.generate(points, elements, patches, nb)
    U2.connect!(cells, faces, mesh_nodes, bounds, nb)
    raw = U2.Mesh2(cells, faces, bounds, mesh_nodes)
    U2.process_geometry!(raw)
    U2.update_mesh_format(raw, Int32, Float64)
end

@testset "two faces between the same cells: $Field" for (Field, Eqn, φ, components) ∈ (
        (ScalarField, ScalarEquation, 1.0, ((nothing, :b, 1.0),)),
        (VectorField, VectorEquation, [1.0, 2.0, 0.0], ((XDir(), :bx, 1.0), (YDir(), :by, 2.0))))
    mesh = shared_faces_mesh()
    @test length(mesh.faces) == 11
    T = Field(mesh)
    BCs = assign(region=mesh, (T=[Dirichlet(:left, 0φ), Dirichlet(:right, 3φ), Zerogradient(:sides)],)).T
    eqn = (Time{SteadyState}(T) - Laplacian{Linear}(ConstantScalar(1.0), T) == Source(Field(mesh))) → Eqn(T, BCs)
    discretise!(eqn, T, config)
    for (component, b, φi) ∈ components
        isnothing(component) || update_equation!(eqn, config)
        apply_boundary_conditions!(eqn, BCs, component, 1, config)
        @test Matrix(eqn.equation.A.parent) \ getproperty(eqn.equation, b) ≈ φi*[0.5, 1.5, 2.5]
    end
end

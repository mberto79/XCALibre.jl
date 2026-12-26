# shared Laplace case setup for distributed tests (box = 3D correctness/perf, fine2d = scaling)

using XCALibre.Testing: bound

box_mesh() = UNV3D_mesh(
    joinpath(pkgdir(XCALibre, "examples/0_GRIDS"), "3d_box_1000x1000x1000mm_10.unv"), scale=0.001)
fine2d_mesh() = UNV2D_mesh(
    joinpath(pkgdir(XCALibre, "examples/0_GRIDS"), "finer_mesh_laplace.unv"))

const box_bcs = (T=[Dirichlet(:x_min, 50.0), Zerogradient(:x_max), Dirichlet(:y_min, 10.0), Zerogradient(:y_max),
    Zerogradient(:z_min), Zerogradient(:z_max)],)
const fine2d_bcs = (T=[Dirichlet(:left_wall, 50.0), Zerogradient(:right_wall), Dirichlet(:bottom_wall, 10.0),
    Zerogradient(:upper_wall)],)

# (model, config, keywords of Simulation)
function laplace_case(mesh, boundaries; iterations=20, convergence=1e-10, precision=FullPrecision(), rtol=1e-12)
    model = Physics(time=Steady(), material=ConductingSolid(rho=1.0, cp=1.0, kappa=1.0), energy=Conduction(), domain=mesh)
    solver = SolverSetup(solver=Cg(), preconditioner=Jacobi(), convergence=convergence, relax=1.0, rtol=rtol, atol=1e-14,
        itmax=1000, precision=precision)
    config = Configuration(; solvers=(T=solver,), schemes=(T=Schemes(),), boundaries, initial=(T=15.0,))
    model, config, (; runtime=Runtime(; iterations), output=nothing, workgroup=64)
end

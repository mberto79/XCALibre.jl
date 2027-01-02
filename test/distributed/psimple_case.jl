# shared incompressible cases for the gates (BFS + lid-driven cavity, 2D laminar).
# Fixed iteration budget (convergence=1e-15 unreachable) + tight inner tolerances make the
# outer trajectory solver-agnostic (Krylov vs PETSc KSP), so fields compare at 1e-6.

using XCALibre.Testing: bound

bfs_mesh() = UNV2D_mesh(
    joinpath(pkgdir(XCALibre, "examples/0_GRIDS"), "backwardFacingStep_10mm.unv"), scale=0.001)
cavity_mesh() = UNV2D_mesh(
    joinpath(pkgdir(XCALibre, "examples/0_GRIDS"), "quad40.unv"), scale=0.001)

const bfs_bcs = (
    U = [Dirichlet(:inlet, [0.5, 0.0, 0.0]), Extrapolated(:outlet), Wall(:wall, [0.0, 0.0, 0.0]), Symmetry(:top)],
    p = [Extrapolated(:inlet), Dirichlet(:outlet, 0.0), Extrapolated(:wall), Symmetry(:top)])

# quad40 patches: inlet/outlet/top/bottom; lid = top
const cavity_bcs = (
    U = [Wall(:inlet, [0.0, 0.0, 0.0]), Wall(:outlet, [0.0, 0.0, 0.0]), Dirichlet(:top, [1.0, 0.0, 0.0]),
        Wall(:bottom, [0.0, 0.0, 0.0])],
    p = [Zerogradient(:inlet), Zerogradient(:outlet), Zerogradient(:top), Zerogradient(:bottom)])

# (model, config, keywords of Simulation)
function incompressible_case(mesh, boundaries; iterations, pref=nothing, p_precon=Jacobi(), U_precon=Jacobi(),
        precision=FullPrecision(), rtol=1e-8, workgroup=64)
    model = Physics(time=Steady(), flow=Incompressible(), material=Newtonian(nu=1e-3), domain=mesh)
    solvers = (
        U = SolverSetup(solver=Bicgstab(), preconditioner=U_precon,
            convergence=1e-15, relax=0.8, rtol=rtol, atol=1e-12, itmax=2000, precision=precision),
        p = SolverSetup(solver=Cg(), preconditioner=p_precon,
            convergence=1e-15, relax=0.2, rtol=rtol, atol=1e-12, itmax=2000, precision=precision))
    config = Configuration(algorithm=SIMPLE(; pref), solvers=solvers, schemes=(U=Schemes(divergence=Linear()), p=Schemes()),
        boundaries=boundaries, initial=(U=[0.0, 0.0, 0.0], p=0.0))
    model, config, (; runtime=Runtime(; iterations), output=nothing, workgroup, progress=false)
end

# owned-cell max |Δ| against a serial reference indexed by original global id
function field_errors(dm, sim, Us_x, Us_y, ps)
    n = dm.partition.n_owned
    orig = dm.orig_cells
    ux, uy, pv = Array(sim[:U].x.values), Array(sim[:U].y.values), Array(sim[:p].values)
    dux = maximum(abs.(ux[1:n] .- Us_x[orig[1:n]]); init=0.0)
    duy = maximum(abs.(uy[1:n] .- Us_y[orig[1:n]]); init=0.0)
    dp = maximum(abs.(pv[1:n] .- ps[orig[1:n]]); init=0.0)
    dux, duy, dp
end

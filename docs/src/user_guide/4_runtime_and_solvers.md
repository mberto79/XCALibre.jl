# Runtime and solvers
*Final steps before launching a simulation*

## Steady and transient runs
---

The `time` of a `Simulation` says all there is about how a run advances: `Steady` or `Transient`, the time scheme, the time
step, the length and what ends it.

```julia
time = Steady(iterations=2000)                          # ends when the residuals are below 1e-7
time = Steady(iterations=5000, stop_when=Converged(1e-6; p=1e-5))
time = Transient(BDF2(); dt=1e-3, end_time=0.5)
time = Transient(dt=Adaptive(initial=1e-4, max_courant=0.8), end_time=0.5, outer_loops=2)
sim = run!(Simulation(model, config; time, stop_at=WallTime(hours=23.5), report=Iterations(50)))
```

- `stop_at` ends the run cleanly before the limit of a job, and `report` says how often the console prints the residuals.
- Field output is `output = Output(every=Iterations(n))`.
- A steady `Godunov` run marches in pseudo-time, an option of the algorithm: `Godunov(pseudo_time=LocalTimeStepping(...))`.

```@docs; canonical=false
Steady
Transient
Adaptive
LocalTimeStepping
Converged
Settled
Below
Diverged
```

## Configuration object
---

The numerics of a case are wrapped in a `Configuration` object: the algorithm, the discretisation schemes and the
linear solvers of each field, the boundary conditions and the initial values.

```@docs; canonical=false
Configuration
```

## Initialising fields
---

The flow solvers perform better from a sensible initial guess. `Configuration(initial = (U = [1.0, 0.0, 0.0], p = 0.0))`
gives the value each field starts from: a number or vector, a function of the cell centre `x -> ...`, a region
(`Box(lo, hi; inside, outside=0)`, `Sphere(centre, radius; inside, outside=0)`) or, for the velocity,
`PotentialFlow()`. Fields left out start at zero; the energy models take the temperature, `initial = (T = 300.0,)`.

A uniform initial guess leaves a velocity field that does not satisfy continuity, which the first few solver iterations must work off before making physical progress. For external and internal flows around bodies, a potential-flow field is a much better starting point: it already satisfies continuity and carries the shape of the geometry.

`PotentialFlow()` solves a velocity-potential equation on the mesh and sets the velocity to the resulting divergence-free field. By default it starts from rest, so the flow is driven by the velocity boundary conditions alone (`from_rest=false` projects the velocity of the other initial values instead). Boundary conditions for the potential are inferred from those of the pressure, so no extra setup is needed.

```@docs; canonical=false
PotentialFlow
```

```julia
config = Configuration(; schemes, solvers, boundaries, initial = (U = PotentialFlow(ncorrectors=5), p = 0.0))
sim = run!(Simulation(model, config; time))
```

On meshes with appreciable non-orthogonality, pass `ncorrectors` to run non-orthogonal correctors on the potential equation. Set it to zero for orthogonal meshes.

Fields can also start from an OpenFOAM time directory on the same mesh: the output of an earlier run (`Output(format=OpenFOAM())`) or of OpenFOAM itself (binary or ASCII). `initial = FromFile("100")` reads every field of the case the directory holds; `initial = (U = FromFile("100"), p = 0.0)` reads one. A distributed run reads its rank's part, `processor<rank>/100`. If a `constant/polyMesh` stands beside the directory it must be the simulation's mesh.

```@docs; canonical=false
FromFile
```

## AMG preconditioner
---

Algebraic multigrid is a preconditioner: `solver` picks the outer iteration and `preconditioner = AMG(...)` the multigrid. Use `solver = Cg()` for symmetric systems such as incompressible pressure, `solver = Bicgstab()` for non-symmetric ones (compressible pressure, momentum, scalars) and `solver = Richardson()` for plain V-cycles with no Krylov acceleration.

```julia
SolverSetup(
    solver = Cg(),
    preconditioner = AMG(),
    rtol = 0.0,
    atol = 1e-5
)
```

`AMG(coarsening; smoother, sweeps, coarsest, refresh, native)`:

- `coarsening`: how cells are grouped into coarse levels.
  - `Pairwise(merges=2)` (default): each cell is paired with the neighbour it is most strongly coupled to, `merges` times per level, so each level has about a quarter of the rows of the one above. Couplings across faces facing y and z count 1% and 2% more, so equal couplings, as between uniform cells, pair in one fixed direction however the cells are numbered, building compact box-shaped aggregates. Transfers between levels are piecewise constant and kept as lists of each aggregate's cells, never as sparse matrices, with each level's cells renumbered so an aggregate's cells are contiguous. Cheap to build, light on memory and robust for non-symmetric matrices.
  - `SmoothedAggregation(; threshold=0.0)`: larger aggregates with a smoothed interpolation; fewer iterations on hard symmetric problems at a higher setup and memory cost. The interpolation is not smoothed for a non-symmetric matrix, unless `weight` is given.
  - `RugeStuben(; threshold=0.25)`: classical AMG, serial meshes only (on a distributed mesh use `BoomerAMG()`).
- `smoother`: `Jacobi()` (default), `Chebyshev(; degree=3)`, and on the CPU `GaussSeidel()`, `SymGaussSeidel()`, `SOR(ω)`, `SSOR(ω)`. `Jacobi(weight=4/3)` relaxes each level by `weight/λmax`, with λmax the largest eigenvalue of D⁻¹A there; `SOR` and `SSOR` take the relaxation factor `ω` directly.
- `sweeps`: smoother sweeps before and after the coarse correction on each level. `sweeps = 2` means two before and two after, `sweeps = (0, 2)` none before and two after, and `Sweeps(pre, post; grow, max)` adds `grow` sweeps per level down to at most `max`; more sweeps on coarse levels, where they are cheap, strengthen the cycle at little cost. Defaults to 2 for `Jacobi()` and 1 otherwise.
- `coarsest = 4096`: coarsening stops once a level has at most this many rows.
- `refresh = 5`: the coarse levels are recomputed from the current matrix every `refresh` solves; the solves of one time step (one stage of it with `TRBDF2` or `ESDIRK3`) of an equation of diffusion alone, such as the pressure of `PISO`, count once. The aggregates and interpolation are kept while the sparsity pattern is unchanged; natively the finest level always uses the current matrix. Use `refresh = 1` to recompute at each of them.
- `native = NativeAMG(...)`: settings of XCALibre's own AMG, which a distributed mesh does not use (below).

`SolverSetup(precision = MixedF32())` keeps the outer iteration and finest level in the equation's precision and stores the coarse levels in Float32, about halving the hierarchy's memory.

```julia
SolverSetup(
    solver = Bicgstab(),
    preconditioner = AMG(SmoothedAggregation(); smoother = SymGaussSeidel(), sweeps = (0, 2)),
    rtol = 0.0,
    atol = 1e-5
)
```

`Cg()` rejects a non-symmetric matrix. A typical non-symmetric case is the pressure equation in compressible flow, where the implicit pressure convection is upwinded; `examples/2D_cylinder_transonic_RANS_AMG_BICGStab.jl` solves it with `Bicgstab()` and AMG. For an equation with convection the coarse levels are formed so that they stay accurate where the flow is compressed, as at a shock (`near_null` below); nothing has to be set. If `Bicgstab()` breaks down (the shadow residual going orthogonal, or the stabilising step collapsing) the half-step iterate is kept and the solve restarts with a fresh shadow residual, at most twice. `Cg()` switches to its flexible form when the V-cycle is not symmetric (`scale_correction`, unequal `pre` and `post`, or a forward-only smoother), which tolerates the non-symmetric preconditioner; a symmetric V-cycle remains the better partner for `Cg()`.

!!! note "Earlier spellings"
    Earlier keywords and types still work for now, each with a one-time deprecation warning naming the current spelling: `AMG(coarsening=..., pre_sweeps=..., coarse_refresh_interval=..., max_coarse_rows=..., coarse_solve=..., scale_correction=..., fuse_levels=...)`, `Geometric()`, `SmoothAggregation()`, `AMGJacobi()`, `AMGChebyshev()`, `AMGGaussSeidel()`, `AMGSOR()` and the `OnDevice*`/`OnHost` coarse solves. `SolverSetup(solver = AMG(mode = Cg()))` becomes `solver = Cg(), preconditioner = AMG(...)`, `AMGSolver()` is `Richardson()`, and `GAMG()` returns the `AMG()` of PETSc's GAMG defaults. `AMG(coarse_storage = Float32)` is now `precision = MixedF32()`.

### Native settings

`NativeAMG(; coarse=Direct(), scale_correction=nothing, near_null=nothing, fuse=0)`:

- `coarse`: the coarsest-level solve, visited on every V-cycle.
  - `Direct(; max_rows=512)` (default): exact solve. On a GPU the factor stays on the device while the coarsest level has at most `max_rows` rows, otherwise it is solved on the host; `max_rows = 0` always uses the host.
  - `Smoothed(smoother=Chebyshev(degree=10); sweeps=1)`: fixed sweeps of `Jacobi()` or `Chebyshev()` on the device, a fixed linear operator valid with `Cg()`. Suits a large `coarsest` on a GPU.
  - `Iterative(solver=Bicgstab(); rtol=1e-2, itmax=50)`: a Jacobi-preconditioned Krylov solve on the device. It depends on the right-hand side, so it needs `solver = Richardson()`.
  - On a CPU backend every choice is a `Direct()` solve.
- `scale_correction`: scales each coarse correction by `(r·c)/(c·Ac)`, the factor that minimises the error in the energy norm. By default on for symmetric matrices with every solver but `Bicgstab()`, which converges more reliably without it.
- `near_null`: the number of Jacobi sweeps that approximate the solution `w` of `Aw = 0`; the coarse levels are those of `A⋅diag(w)`, which interpolation by constants represents well even where the solution changes strongly from cell to cell. By default 5 for an equation with convection and 0 for a symmetric matrix, where `w` is constant.
- `fuse`: with `Pairwise()`, the number of coarse levels below the finest that are not stored but applied through the finer matrix. Saves memory at the cost of extra matrix products per V-cycle; worthwhile when the hierarchy does not fit on a GPU. Needs `Jacobi()` or `Chebyshev()`.

```julia
SolverSetup(solver = Richardson(), preconditioner = AMG(coarsest = 8000,
    native = NativeAMG(coarse = Smoothed(Chebyshev(degree = 8)))))
```

### AMG on a distributed mesh

On a distributed mesh `AMG(...)` runs as PETSc's GAMG with its settings translated:

- `Pairwise()` → `-pc_gamg_agg_nsmooths 0` (unsmoothed aggregation); `SmoothedAggregation(; threshold)` → `-pc_gamg_agg_nsmooths 1 -pc_gamg_threshold <threshold>`. Aggressive coarsening is off (`-pc_gamg_aggressive_coarsening 0`) to mirror the native levels.
- `Jacobi(; weight)` → Richardson with Jacobi and scale `weight/2`; `Chebyshev(; degree, eig_ratio, lambda_scale)` → PETSc's Chebyshev with Jacobi, degree as `-mg_levels_ksp_max_it`, bounds as `-mg_levels_ksp_chebyshev_esteig`; `GaussSeidel()`, `SymGaussSeidel()` → PETSc's SOR within each rank.
- `sweeps` → `-mg_levels_ksp_max_it`, with a separate up smoother (`-pc_mg_distinct_smoothup`) when `pre ≠ post`.
- `coarsest` → `-pc_gamg_coarse_eq_limit`; `refresh = N` → the preconditioner is held for `N` solves and its coarse operators recomputed on the next, keeping the interpolation (`-pc_gamg_reuse_interpolation`).
- With any outer iteration other than `Cg()` the aggregation graph is symmetrised (`-pc_gamg_graph_symmetrize`), so non-symmetric matrices are supported; with convection in the equation the interpolation is not smoothed (`-pc_gamg_agg_nsmooths 0`).

What differs from the native AMG:

- GAMG builds its aggregates with its own (MIS) algorithm, not pairwise, so `Pairwise(merges)` is not used and hierarchies and iteration counts are close, not identical.
- `Jacobi()` damps each level by `weight/λmax` natively; PETSc uses one scale, `weight/2`, exact for `λmax ≈ 2`.
- Between refreshes PETSc applies the whole stored preconditioner, while the native AMG updates its finest level every solve.
- GAMG takes no account of strong compression (`near_null`). It solves the pressure of a transient `Compressible` flow; for a steady transonic one, where it may not converge, use `Bicgstab()` with `Jacobi()`.
- `NativeAMG` settings are not used; when they differ from the defaults one info message lists them.

Settings GAMG cannot express stop the run: `RugeStuben()` (use `BoomerAMG()`), `Sweeps(grow > 0)`, `Chebyshev()` with more than one sweep, `SOR`/`SSOR` with `ω ≠ 1`, and `SmoothedAggregation(weight, near_nullspace)` with a weight other than 0 and 4/3.

The rules for every preconditioner are listed in the preconditioners section of the numerical setup page.

## Launching flow solvers
---

`run!(sim)` runs the algorithm of the configuration and returns the simulation. Its fields hold the solution (`sim[:U]`) and `sim.log` the convergence history (`sim.log.Ux.initial_residual`).

The residual of each field is the normalised residual `Σᵢ|bᵢ - (Ax)ᵢ| / Σᵢ|Aᵢᵢxᵢ|` of its assembled system, evaluated on the current field `x` just before the linear solve, so it measures how far the previous iteration's fields are from satisfying this iteration's equations. It does not depend on the linear solver, its preconditioner, precision or tolerances, nor on whether the run is serial, distributed or on a GPU. When the field is zero everywhere (a common initial pressure), the denominator is zero and the unnormalised `Σᵢ|bᵢ - (Ax)ᵢ|` is reported for that iteration.

```@docs; canonical=false
run!(::XCALibre.Driver.Simulation)
```

`run!` shows a progress bar with the current iteration and residuals. Pass `progress=false` to turn it off:

```julia
sim = run!(Simulation(model, config; time = time, output = nothing, overwrite = true, progress = false))
```

We recommend `progress=false` for large-scale runs that are not on a local PC, such as batch jobs on a cluster, where the progress bar only fills the job's log. The residual history in `sim.log` is the same either way.

The momentum equation of every flow solver carries the full viscous stress, ∇·τ with τ = μ_eff (∇U + (∇U)ᵀ - ⅔ (∇·U) I). The part ∇·(μ_eff ∇U) is discretised implicitly as a Laplacian, and the rest, ∇·(μ_eff dev2((∇U)ᵀ)) with dev2(A) = A - ⅔ tr(A) I, is added as an explicit face flux, evaluated at every assembly from the current velocity gradient. For a constant viscosity in incompressible flow this source is zero, since ∇·(∇U)ᵀ = ∇(∇·U); it matters wherever the effective viscosity varies, as it does with any turbulence model. At boundary faces the flux uses the owner-cell gradient with its normal derivative taken from the velocity condition: (U_b − U_c)/δ for fixed values (`Wall`, `Dirichlet`, `RotatingWall`, and `DirichletFunction` evaluated at the face and the current time), the prescribed gradient for `NeumannFunction` evaluated at the face and the current time, zero for `Zerogradient`, `Extrapolated` and `Outlet`, and the mirrored value for `Slip` and `Symmetry`; periodic faces are treated as internal faces between the two cells of a pair.

The steady algorithms (`SIMPLE` for `Incompressible` flows and `CSIMPLE` for `Compressible` and `WeaklyCompressible` flows, the defaults of `Steady()` models) have consistent (SIMPLEC) variants, `SIMPLEC()` and `CSIMPLEC()`. By default, the pressure equation and the velocity correction use rD = V/a_P, the inverse diagonal coefficient of the under-relaxed momentum matrix. Because a_P grows as the velocity relaxation factor α_U decreases, rD scales roughly with α_U, so the pressure correction is over-damped and has to be compensated by pressure under-relaxation. With the consistent coupling the pressure Laplacian and the velocity and face-flux corrections use rDt = V/(a_P + Σ a_N), the inverse row sum of the momentum matrix, which does not shrink with α_U; the extra terms (rDt - rD)∇p are added to the predicted velocity and face fluxes, so the converged solution is the same. Incompressible runs then need little or no pressure under-relaxation. In compressible flow the weak Laplacian of the default coupling also loses weight against the compressibility term ∇·(ψ ((H/a_P)·S) p) of a `Compressible` fluid; in transonic flow this can amplify round-off from one iteration to the next until the run diverges, even for a uniform free stream on some meshes. The consistent coupling keeps the Laplacian's weight and is worth trying when a steady transonic run diverges. `SIMPLEC` works on distributed meshes:

```julia
config = Configuration(algorithm = SIMPLEC(); schemes, solvers, boundaries, initial)
```

The transient algorithms have no consistent variant.

### Memory of the face flux

`U` is stored in the cells, and mass is conserved by the fluxes through the faces. In a transient run the flux of the new step starts partly from the old velocity, which a face can take from its own old flux or from the cells around it. `flux_memory` of `PISO`, `CPISO`, `VOFPISO`, `DriftFluxPISO` and `Coupled` sets which:

- `FullFluxMemory()`: its own old flux. This is the default, except with an LES model.
- `NoFluxMemory()`: interpolated from the cells. This is the default with an LES model (`Smagorinsky`, `WALE`, `KEquation`).
- `LimitedFluxMemory()`: its own old flux, reduced where it disagrees with the cells.

```julia
config = Configuration(algorithm = PISO(flux_memory = NoFluxMemory()); schemes, solvers, boundaries, initial)
```

The steady algorithms keep no old flux. The choice matters to a transient run in two ways:

- **A transient run that settles to a steady state, or takes very small steps, needs the memory.** Without it the result depends on the time step, and the pressure starts to alternate from cell to cell as the step shrinks. In a lid-driven cavity (Re = 100, 32² cells) the pressure differs from that of the steady solver by:

| **Time step** | **Full** | **Limited** | **None** |
|:---|:---|:---|:---|
| 0.02 | 2.2% | 1.0% | 1.6% |
| 0.002 | 2.3% | 2.9% | 10% |
| 0.0002 | 2.3% | 7.8% | 18% |

- **LES is more accurate without it.** Viscosity keeps the face flux close to the cell velocity in a resolved flow. In coarse LES with `Linear()` convection little does, the two depart (15 to 30%), and the large eddies lose energy. In decaying isotropic turbulence (`WALE(C=0.5)`, `BDF2()`) the energy of the large scales, against experiment, is:

| **Cells** | **Full** | **Limited** | **None** |
|:---|:---|:---|:---|
| 32³ | −30% | −15% | −6% |
| 64³ | −21% | −8% | −4% |

!!! warning "LES with a very small time step"
    With `NoFluxMemory()` nothing couples the pressure of neighbouring cells as the time step goes to zero. If a Courant number far below 0.1 is needed, look at the pressure field for values that alternate from cell to cell, and use `LimitedFluxMemory()` if they do.

A simulation without a turbulence model takes `FullFluxMemory()`. Give `NoFluxMemory()` for a DNS or an implicit LES.

`Coupled()` solves momentum and continuity of an `Incompressible` flow together instead of one after the other. Each pass linearises the convection and solves for `U` and `p` with a flexible Krylov method, whose preconditioner is a momentum solve and two pressure solves with the settings of `solvers.U` and `solvers.p`. Its Krylov iterations per pass do not grow with the mesh, and a steady run takes far fewer passes than with `SIMPLEC`. On a lid-driven cavity at Re = 1000 (8 CPU threads) the time to the same residual was 0.5 of that of `SIMPLEC` on 128² cells and 0.37 on 256² (0.26 on a GPU); on small meshes the segregated algorithms are as fast. Suggested settings:

```julia
solvers = (
    U = SolverSetup(solver = Bicgstab(), preconditioner = AMG(), relax = 0.99, rtol = 0.3),
    p = SolverSetup(solver = Cg(), preconditioner = AMG(), rtol = 0.1))
config = Configuration(algorithm = Coupled(); schemes, solvers, boundaries, initial)
```

- The pressure takes `relax = 1`; any other value is an error. Lower the relaxation of `U` (0.9 to 0.95) when the residuals stall, as they can on non-orthogonal meshes with a second-order convection scheme, whose explicit corrections are lagged by a pass.
- `rtol` (default 0.3) is the reduction of the coupled residual per pass. A transient run with one pass per step solves each step only as tightly as this: use `rtol = 1e-3` or less. There is no splitting error to correct, so no pressure correctors.
- It keeps two vectors of `U` and `p` for each of `memory` iterations (default 15): 960 bytes per cell in 3D with `Float64`.
- With tight inner solves and at the same relaxation of `U`, the solution is that of `SIMPLE`.

## Automatic differentiation

With `using ForwardDiff`, the derivatives of any result with respect to the inputs of a case come from the run itself: which input matters, how uncertain the result is, which inputs give a wanted result. Write the case as a function of its parameters and give `Simulation` their number type:

```julia
using XCALibre, ForwardDiff

function flow(p)
    speed, nu = p
    ... # the case as usual, with `speed` at the inlet and the viscosity `nu`
    Simulation(model, config; time, output=nothing, value_type=eltype(p))
end
pressure_drop(p) = surface_average(run!(flow(p)), :p, :inlet)

ForwardDiff.gradient(pressure_drop, [1.5, 1e-3])
```

There are three ways:

| Use | Function | Runs | Cost |
|---|---|---|---|
| few parameters, any result; `ForwardDiff.hessian` for second derivatives | `ForwardDiff.gradient(result, p)` | steady and transient; CPU, GPU and several processes | grows with the number of parameters: one more linear solve each |
| many parameters, one steady equation | [`adjoint_gradient`](@ref)`(case, objective, p)` | a linear equation of a scalar; on a non-orthogonal mesh, or with `LinearUpwind()` or a limiter, also `using Enzyme`, on one process | one run and one transposed solve |
| many parameters, a steady flow with its turbulence and heat | `adjoint_gradient(case, PatchSum(:wall, (fields, face, p) -> ...), p)` or `CellSum((fields, cell, p) -> ...)` | a converged run with `SIMPLE`, `SIMPLEC`, `CSIMPLE` or `CSIMPLEC`, or of equations of your own solved one after the other, on one process | one run and one linear system of all unknowns |

A run of 10⁶ cells with `KOmegaSST()` takes 97 ms per iteration on a GPU with 8 GB, 206 ms with one derivative and 414 ms with three. The adjoint of a flow makes an LU factorisation of its system, which takes 11 s and 2 GiB for 10⁴ cells in 2D and grows quickly with the mesh. When it does not fit in the free memory a message says so, and the system is solved by iterations, which is much slower: use a coarser mesh or, with few parameters, `ForwardDiff.gradient`.

The page [Derivatives of a simulation](../examples/09_2d-sensitivities-and-design.md) shows each on a case. Runs with derivatives write no files and take no monitors, checkpoints or restarts. `Coupled()`, `newton!`, equations solved as one block, implicit steps of `Godunov()`, interfaces, components and mixed precision are refused.

## Restarting simulations
---

A `Simulation` keeps its fields and the state of its algorithm, so calling `run!(sim)` again continues the run: a run split into several `run!` calls (for example, to look at forces every few hundred iterations) retraces the uninterrupted run. A new `Simulation` starts afresh from its initial values.

A run can also be resumed in a new Julia session from a checkpoint. `checkpoint=Checkpoint(every=Iterations(1000), keep=2)` (or `every=WallTime(minutes=30)`) writes the state of the run under `checkpoints/<iteration>/`, and again when the run ends; `restart=LatestCheckpoint()` (or `restart="checkpoints/<iteration>"`) continues from it with the same iteration and time numbering, as if the run had not stopped. `log.txt`, `residuals.csv` and the monitor files are cut back to the checkpoint and continued. The resumed run repeats the uninterrupted one to the bit (on a distributed mesh, a PETSc `AMG(refresh>1)` preconditioner is rebuilt from the checkpoint and the run agrees to the solver tolerance); numerical settings other than the time scheme and `flux_memory` may be changed in between (the log lists them); the mesh may not. The number of ranks may: the fields are gathered by global cell and face number, and the run continues as the uninterrupted one to round-off (not on a mesh read from a decomposed OpenFOAM case, which has no global face numbers). A distributed run writes each rank's part under `checkpoints/processor<rank>/<iteration>/`; `latest` is updated only once every part is complete, so a run killed while writing leaves the previous checkpoint usable.

```julia
sim = run!(Simulation(model, config; time = time, output = nothing, overwrite = true, restart = LatestCheckpoint(), checkpoint = Checkpoint(every=Iterations(1000))))
```

Every OpenFOAM output time is also a restart point, in serial as in a distributed run: `restart = 500` (an iteration, steady) or a time (transient) continues from the fields and the face flux written then, with the same numbering. Output holds the fields and the flux only, so a steady or Euler run continues exactly and a higher-order scheme restarts with a backward Euler step; a checkpoint holds the rest of the state an algorithm keeps between steps.

A finished simulation can start another case on the same mesh, for example a steady solution a transient run: `initial = FromSimulation(steady)` in the `Configuration` of the new case starts every field the two cases share at its value in `steady`.

```@docs; canonical=false
FromSimulation
```

# Numerical setup
*Available discretisation schemes, linear solvers and preconditioners*

## Discretisation schemes
---

Part of the methodology to solve the various model equations using the Finite Volume Method (FVM) is to discretise each equation term, essentially, this process linearises the partial differential equation so that it can be represented as a system of linear equations, which can be solved using linear algebra along with iterative solvers. This section presents the discretisation schemes currently available in XCALibre.jl.

Discretisation schemes in XCALibre.jl are organised under the abstract type `AbstractScheme`. As shown previously, a list of available schemes can be found using the  `subtypes` function:

```@repl
using XCALibre # hide
using AbstractTrees # hide
# import Main.subtypes as subtypes # hide
    using InteractiveUtils # hide
AbstractTrees.children(d::DataType) = Main.subtypes(d) # hide
print_tree(AbstractScheme) # hide
```

### Schemes available 
---
#### Time schemes

| **Scheme** | **Description** |
|:-------|:------------|
| SteadyState | sets the time derivative to zero |
| Euler | First order implicit Euler scheme (implicit)|
| CrankNicolson | Second order midpoint scheme (implicit), undamped: `CrankNicolson()` |
| GeneralizedAlpha | Second order generalized-α scheme (implicit): `GeneralizedAlpha(ρ∞)` damps the highest frequencies by ρ∞ per step |
| BDF2 | Second order backward differentiation (implicit), damps stiff modes |
| TRBDF2 | Second order in two implicit stages, damps stiff modes; estimates the error of a step |
| ESDIRK3, ESDIRK4 | Third and fourth order in three and five implicit stages, damp stiff modes; estimate the error of a step |

`CrankNicolson()` and `GeneralizedAlpha(ρ∞)` solve each step at ``t^{n+\alpha_f}``: every unknown, the equation of state, boundary values and sources are evaluated there, and the step ends by advancing each field to the new time level,

```math
\phi^{n+1} = \phi^n + \frac{\phi^{n+\alpha_f} - \phi^n}{\alpha_f}, \qquad \alpha_f = \frac{1}{1 + \rho_\infty}, \quad \alpha_m = \frac{3 - \rho_\infty}{2(1 + \rho_\infty)}.
```

`GeneralizedAlpha(1)` has ``\alpha_f = \alpha_m = 1/2`` and is the implicit midpoint rule, which `CrankNicolson()` implements without keeping a rate: for a linear problem it is the trapezoidal rule. `GeneralizedAlpha` keeps the rate of each unknown and evaluates it at ``t^{n+\alpha_m}``; with ``\rho_\infty < 1`` it damps the highest frequencies by the factor ``\rho_\infty`` per step and stays second order (0.4 to 0.7 suits LES), and ``\rho_\infty = 0`` damps them in one step, as `BDF2` does. A field written by a `Time` term with a density is advanced as ``\rho\phi``.

`BDF2()` evaluates every term at ``t^{n+1}``, from the two previous levels, with ``r = \Delta t^n/\Delta t^{n-1}``:

```math
\left(\frac{\partial \rho\phi}{\partial t}\right)^{n+1} = \frac{1}{\Delta t^n}\left(\frac{1 + 2r}{1 + r}(\rho\phi)^{n+1} - (1 + r)(\rho\phi)^n + \frac{r^2}{1 + r}(\rho\phi)^{n-1}\right).
```

`TRBDF2()`, `ESDIRK3()` and `ESDIRK4()` take a step in ``s`` implicit stages with one diagonal coefficient ``\gamma``. The outer passes are repeated at the time ``t^n + c_k\Delta t`` of each stage, so every equation, boundary value, source and model takes its stage values, and the last stage is the solution at ``t^{n+1}``:

```math
(\rho\phi)_k = (\rho\phi)^n + \Delta t\left(\sum_{j<k} a_{kj} F_j + \gamma F_k\right), \qquad F = \frac{\partial \rho\phi}{\partial t}, \quad F_1 = F^n.
```

- A step costs as many solves as it has stages (2, 3, 5) times `outer_loops`. `TRBDF2()` has about a sixth of the error of `BDF2()` at the same time step in an advected vortex.
- The coefficients an equation takes from the last solution (the convecting flux, eddy viscosity) gain one order per outer pass: `TRBDF2()` keeps second order with one pass in `PISO`, `ESDIRK3()` needs `outer_loops=2` and `ESDIRK4()` 3 for their order in a nonlinear flow.
- Each has an embedded solution of another order; their difference estimates the error of the step. `Adaptive(initial=Δt, tolerance=1e-4)` chooses the time step by it: a step whose error exceeds the tolerance is taken again with a smaller ``\Delta t``, and the run report counts them. The error is relative to the root mean square of each unknown, the largest counts, and the smaller of this step and that of `max_courant` is taken (`max_courant=Inf` for the error alone). Give the linear solvers tolerances well below it.

All schemes above first order share these properties:

- `PISO`, `CPISO`, `Coupled` and transient `HeatConduction` accept them, and `Godunov` accepts `BDF2()` and the multi-stage schemes; the other algorithms refuse them with an `ArgumentError`, and one scheme serves every field.
- The first time step of a run, also after a `restart` from written results, is a backward-Euler step (a multi-stage scheme takes one of its own order that needs no rate); a second `run!` and a restart from a checkpoint continue the history.
- Terms treated explicitly (the convecting face flux, the eddy viscosity, the lagged coefficients of the turbulence equations) are extrapolated to the evaluation time from the two previous steps; under `CrankNicolson()` and `GeneralizedAlpha(ρ∞)`, from the values at the evaluation times of those steps, with every unknown, as ``\phi^{n+1}`` carries oscillations that these schemes damp little or not at all.
- This extrapolation limits the time step. In the flow past a cylinder, `PISO` with one outer pass was right up to a Courant number of about 3 and gave false velocities from about 4, under `BDF2()` as under `CrankNicolson()`. Use `outer_loops=2` for larger steps.
- Incompressible pressure is a constraint, not a state: `PISO` and `Coupled` keep it at ``t^{n+\alpha_f}`` for the next step and write ``p^{n+1}`` from its two last midpoint values. In `CPISO` pressure is a state and is advanced with the rest; `CrankNicolson()` leaves its stiff acoustic modes undamped, so `GeneralizedAlpha(ρ∞ < 1)` or `BDF2()` suits low-Mach compressible runs.
- `CPISO` couples energy and pressure within each outer pass (the energy equation is solved after the pressure, with the continuity density), so 2 outer passes (`outer_loops=2`) give second order in an acoustic wave; with `SensibleEnthalpy` in a flow at Mach 0.3, 3 to 4 passes are needed.
- `relax` below 1 changes the equations solved in each step and lowers the order.
- With `dt=Adaptive(...)`, let the time step change gradually under `BDF2()` (`max_grow` and `min_shrink` close to 1); the multi-stage schemes take any change of step.
---
#### Laplacian schemes

| **Scheme** | **Description** |
|:-------|:------------|
| Corrected() | The two cells of each face, with an explicit correction of the part of the gradient along the face where the mesh is not orthogonal (the default) |
| Orthogonal() | The two cells alone, for orthogonal meshes |
---
#### Divergence schemes

| **Scheme** | **Description** |
|:-------|:------------|
| Linear | 2nd order central difference |
| Upwind | 1st order upwind scheme |
| Bounded(s) | Scheme `s` with the continuity error of the face fluxes times the cell value removed from the diagonal, for steady runs (`Bounded(Upwind())`) |
| LUST | 1st/2nd order mixed scheme (fixed at 75% Linear - 25% Upwind) |
| LUSTDC | `LUST` in deferred-correction form: upwind matrix coefficients with the 75% (Linear - Upwind) part of the face value added explicitly |
| LUSTLU | `LUST` coefficients in the matrix plus an explicit gradient correction of its upwind quarter (as `LinearUpwind`); for transient and LES runs, needs a gradient of the transported field |
| LinearUpwind | 2nd order upwind scheme: upwind matrix coefficients with an explicit (deferred) correction of the face value from the upwind-cell gradient |
| Limited(s) | The face value of scheme `s` limited per face with the downwind value (TVD bound), added explicitly; needs a gradient of the transported field |
| TVD(limiter) | Upwind value plus the share ``\psi(r)/2`` of the downwind difference, with the limiter `VanLeer()`, `MinMod()` or `Superbee()` (also used by `MUSCL`), added explicitly; bounded between the upwind and downwind values, second order on smooth fields; needs a gradient of the transported field |

`Upwind`, `Bounded(Upwind())`, `LinearUpwind`, `Limited(LinearUpwind())`, `TVD` and `LUSTDC` keep the matrix diagonally dominant. `Linear` and `LUST` put central-difference coefficients in the matrix, which loses diagonal dominance where convection dominates and allows oscillations across discontinuities. `Limited(s)` keeps the matrix of `s`.

`LinearUpwind` reconstructs the face value of the upwind cell `U` as ``\phi_f = \phi_U + (\nabla\phi)_U \cdot (\mathbf{x}_f - \mathbf{x}_U)``; the reconstruction is exact for linear fields on any mesh, and the gradient limiter set for the field (`Schemes(limiter=...)`) is applied to the gradient used. A gradient limiter reduces over- and undershoots but does not remove them from a steady solution; `Limited(LinearUpwind())` also bounds the face value between the upwind and downwind cell values and falls back to upwind at local extrema.

An equation binds the gradient its convection scheme needs, limited with `Schemes(limiter=...)` of the field. The non-orthogonal correction of the diffusion terms and the viscous stress read the gradient without the limiter. For the energy equation of a compressible flow the kinetic energy K = |U|²/2 of the explicit flux ∇·(ṁK) takes the face value of the scheme of `T`, and h and K are limited as one total enthalpy H = h + K: its limiter acts on ∇(h + K) and ∇K, h takes their difference, and K is the face value of H less that of h, so that a uniform h + K stays a discrete solution with any scheme.

The gradient of a ghost cell is taken from its owner on distributed meshes.

`LUSTDC` is `LUST` with the same face values but an upwind matrix: the 75% (`Linear` - `Upwind`) part of the face value is added explicitly from the current field, and boundary faces use the `LUST` boundary coefficients. It needs no gradient. A converged steady solution therefore matches `LUST` up to the momentum diagonal used in the face-flux (Rhie-Chow) interpolation, a difference of the same size as changing the velocity relaxation factor. Use it for steady runs (`SIMPLE`, `CSIMPLE`) that diverge with `LUST` where convection dominates. In transient runs the explicit part lags one time step: results match `LUST` as the time step goes to zero, but the scheme becomes unstable at smaller Courant numbers than `LUST`, so `LUST`, which is unchanged, remains the recommended scheme for transient and LES runs. Both use the plain upwind value for the remaining quarter; `LUSTLU` corrects it with the upwind-cell gradient.

`LUSTLU` is the opt-in second-order variant of `LUST` for transient and LES runs. The matrix has exactly the `LUST` coefficients (75% linear, 25% upwind, so the same implicit coupling and time-step limit), and the upwind quarter of the face value is corrected explicitly with the gradient of the upwind cell, `φ_f = ¾ φ_lin + ¼ [φ_U + (∇φ)_U · (x_f − x_U)]`, which removes the first-order dissipation `LUST` retains from that quarter (the gradient is limited with `Schemes(limiter=...)`, as for `LinearUpwind`). On a Taylor-Green vortex at Re 1600 with WALE it raises the kinetic energy at t = 10 by about 37% relative to `LUST`; the stability limit of `PISO` on a Re 100 cylinder is that of `LUST`. `LUST` itself is unchanged and boundary faces use the `LUST` coefficients. It is available for every transported field.

---
#### Boundary faces

A boundary condition relates the value at the centre of a face to the normal gradient there. Where the cells are not orthogonal to the boundary, the normal through the centre of the face passes beside the centre ``\mathbf{x}_P`` of the cell. The value on that normal is

```math
\phi_{P'} = \phi_P + (\nabla\phi)_P \cdot \mathbf{c}, \qquad \mathbf{c} = \mathbf{d} - (\mathbf{d} \cdot \mathbf{n})\mathbf{n}, \qquad \mathbf{d} = \mathbf{x}_f - \mathbf{x}_P
```

and the condition is applied between ``\phi_{P'}`` and the face, in the diffusion terms and the gradients. With `LeastSquares()` gradients a linear field is then exact on cells of any shape, and the diffusion of a scalar is second order up to the boundary. The correction is explicit; `Orthogonal()` leaves it out of the Laplacian. On a strongly sheared cell, whose normal does not meet the face, it fades out, because it would not converge. The value it gives at a face stays within half the distance to the bounds of the field, so that ``k`` remains positive and a volume fraction between 0 and 1.

At an outlet or a far field the flow leaves with the values of the cell, and nothing is known of the gradient outside. `Zerogradient`, `Extrapolated`, `Outlet` and `InletOutlet` therefore give the face the value ``\phi_P`` itself, as convection does at every boundary. At a wall or a plane of symmetry use `Wall`, `Slip`, `Symmetry` or `Neumann(patch, 0)`, for the pressure and other scalars too: these state ``\partial\phi/\partial n = 0`` and take ``\phi_{P'}``. On orthogonal cells the two are the same.

---
#### Gradient schemes

| **Scheme** | **Description** |
|:-------|:------------|
| Gauss | Green-Gauss uncorrected gradient scheme |
| Midpoint | Green-Gauss skew corrected scheme (2 iterations - hardcoded) |
| LeastSquares | Least-squares gradient over the face neighbours, weighted by the inverse squared distance (boundary faces use the boundary value); exact for linear fields on any mesh |
| LsqMidpoint | As `Midpoint`, from the least-squares gradient in one pass: costs less and is exact for linear fields on any mesh with plane faces |

In thin layers of triangles or tetrahedra along a curved wall the cells beside a cell lie at other distances from the wall, and the gradient of `LeastSquares` normal to the wall can fail once their aspect ratio passes about 100, and a run then diverges. The pass of `LsqMidpoint` over the faces restores it; on quadrilaterals and hexahedra in layers all four schemes agree. Where the triangles of such a layer are irregular as well, no scheme is reliable; use quadrilaterals or prisms there.

#### Interpolation to the faces

The flux of the velocity, and any other value at a face for which no convection scheme is asked, is interpolated between the two cells of the face.

| **Scheme** | **Description** |
|:-------|:------------|
| Linear | Linear along the line between the two cell centres (default) |
| SkewCorrected | `Linear` with a step to the centre of the face by the gradient of the field, for meshes where that line passes beside it |

On a mesh of tetrahedra or strongly distorted cells the error of `Linear` does not vanish as the mesh is refined. For laminar flow between parallel plates on tetrahedra it leaves the pressure drop 9 % too high at any resolution; `U = Schemes(interpolation=SkewCorrected(), gradient=LsqMidpoint())` with `p = Schemes(gradient=LsqMidpoint())` brings it within 0.3 %, as does `Midpoint()`. The two schemes are the same on a mesh without skewness, where `SkewCorrected` only costs time. An iteration takes 5 to 16 % longer with it, 15 to 21 % longer with `LsqMidpoint()` too, and about 30 % longer with `Midpoint()` instead.

#### Gradient limiters

| **Scheme** | **Description** |
|:-------|:------------|
| CellBased | Barth-Jespersen: one factor per cell keeps the face-extrapolated values within the neighbour minimum and maximum; `CellBased(level)` blends it with the unlimited gradient |
| Venkatakrishnan | Same bounds as `CellBased` with the smooth limiter function of Venkatakrishnan; `Venkatakrishnan(K)` (default `K = 5`) leaves differences below ε² = (K h)³ unlimited, h being the cell length scale |
| FaceBased | Limit gradient calculation based on face extrapolation |
| MFaceBased | Limit gradient calculation based on face extrapolation in multiple dimensions |

`Venkatakrishnan` changes the limiting factor continuously with the field instead of switching it at the bound; with `K = 0` it limits more than `CellBased` and also limits a linear field on distorted cells. Because ε² is compared with squared differences of the field, the effect of `K` depends on the units of the field and the cell size. Limiters are constructed without the mesh, e.g. `Schemes(divergence=LinearUpwind(), limiter=Venkatakrishnan(5.0))` or `Schemes(limiter=MFaceBased())`.

---
#### Density-based (`Godunov`) algorithm

The density-based algorithm (`algorithm = Godunov(...)`, for a `Compressible()` flow with `energy = TotalEnergy()`) advances the conserved variables ``[\rho, \rho\mathbf{U}, \rho E]`` and does not use the divergence and Laplacian schemes above. Every boundary condition gives its ghost state and wall heat flow by its law, `Robin` and `InletOutlet` included. The viscosity, heat capacity and conductivity of the gas may be laws of the temperature (`Sutherland`, `Polynomial`, `Tabulated`), and `Compressible(gravity=...)` adds a weight that balances the pressure on the faces, so a gas at rest stays at rest. Its inviscid fluxes are set with two keywords of `Godunov`, while the `gradient` of `U`, `p` and `T` is used for the viscous fluxes and for the reconstruction. The `MUSCL` reconstruction reads the gradients of `U`, `p` and ρ limited with the `limiter` of `U` and `p` (ρ takes that of `p`), before its own slope limiter.

| **Keyword** | **Options** | **Description** |
|:-------|:------------|:------------|
| `flux` | `Rusanov()` | Local Lax-Friedrichs flux, most dissipative and robust (default) |
| | `HLLC()` | Harten-Lax-van Leer flux with contact restoration, sharper contacts and boundary layers |
| `reconstruction` | `Upwind()` | 1st order, cell-centred values |
| | `MUSCL(VanLeer())` | 2nd order MUSCL, smooth TVD limiter |
| | `MUSCL(MinMod())` | 2nd order MUSCL, most diffusive TVD limiter |
| | `MUSCL(Superbee())` | 2nd order MUSCL, least diffusive TVD limiter |
| | any convection scheme | its face value for a flux out of and into the cell gives the two states; `MUSCL(limiter)` is `TVD(limiter)` |

The `time` of the case says how the state advances:

| **`time`** | **Description** |
|:-------|:------------|
| `Transient(FEuler(); dt)` | explicit forward Euler, 1st order |
| `Transient(RK2(); dt)` | explicit 2-stage SSP Runge-Kutta, 2nd order |
| `Transient(SSPRK3(); dt)` | explicit 3-stage SSP Runge-Kutta, 3rd order |
| `Transient(scheme; dt)` | solved at the new time, with `Euler()` (the default scheme), `BDF2()`, `TRBDF2()`, `ESDIRK3()` or `ESDIRK4()` |
| `Steady(iterations=n)` | marched to the steady state with `pseudo_time`, each cell with its own step |

The step of an explicit run is fixed, or adjusted every iteration with `dt=Adaptive(initial=..., max_courant=...)` from the CFL condition (convective plus diffusive wave speeds): it grows by at most `max_grow` per iteration and is never above the CFL limit (`min_shrink` does not apply to this explicit algorithm). It has no linear solves, so the flow takes no `solvers`. For example (see `examples/2D_cylinder_supersonic.jl`):

```julia
algorithm = Godunov(flux=HLLC(), reconstruction=MUSCL(VanLeer()))
time = Transient(RK2(); dt=Adaptive(initial=1e-7, max_courant=0.5), end_time=1e-3)
schemes = (U = Schemes(gradient=Gauss()), p = Schemes(gradient=Gauss()), T = Schemes(gradient=Gauss()))
```

With an implicit scheme the step is not bound by the acoustic Courant number, and turbulence equations take the same stages. Each outer pass solves [ρ, ρU, ρE] together, linearised about the last pass, with a Krylov solver set in `solvers.W`:

```julia
algorithm = Godunov(flux=HLLC(), reconstruction=MUSCL(VanLeer()))
solvers = (W = SolverSetup(solver=Bicgstab(), rtol=1e-3),)
config = Configuration(; algorithm, solvers, schemes, boundaries, initial)
time = Transient(TRBDF2(); dt=1e-5, iterations=1000, outer_loops=2)
```

The matrix holds the first-order part of the reconstruction. With `Upwind()` a pass reduces the residual by about three orders, with a linear second-order scheme (`LinearUpwind()`) by one to two, so 2 passes keep second order in time and 3 to 4 the order of the ESDIRK schemes. A slope limiter that switches between passes (`MUSCL`) lets the later passes gain only about a factor of two each. `dt=Adaptive(tolerance=...)` works as for the other algorithms; `max_courant` then refers to the acoustic Courant number.

A steady run marches in pseudo-time, `Godunov(pseudo_time=LocalTimeStepping(max_courant=1.0, start_courant=0.2, ramp=200))`: each cell advances with its own time step from the spectral radius of its faces, `dt_i = CFL / (0.5 Σ_f (|U_i·n_f| + a_i) A_f / V_i + ν_eff Σ_f A_f² / V_i²)`, and the Courant number is ramped from `start_courant` to `max_courant` over `ramp` iterations. Converged fields do not depend on the time step. Its integrator is `RK5()` by default, `LocalTimeStepping(RK3(); ...)` takes another; the multistage schemes `RK3()`, `RK4()` and `RK5()` (Jameson, low storage) allow a larger Courant number and are meant for this use; implicit turbulence equations use the smallest cell time step. The log holds the L2 norms of the density, momentum and energy residuals (`sim.log.rho`, `sim.log.rhoU`, `sim.log.rhoE`); a `Forces(:wall; every=Iterations(50))` monitor records the force history. See `examples/2D_cylinder_supersonic_LTS.jl`.

A boundary patch on which `U`, `p` and `T` are all `Dirichlet` (or `DirichletFunction`) is treated as a far field: the prescribed values are the free stream, and the boundary state is built from the characteristic (Riemann invariant) relations normal to the face, so outgoing waves leave the domain instead of reflecting. Supersonic faces take the interior state (outflow) or the free-stream state (inflow). Patches where `p` or `T` is not Dirichlet keep the reflecting ghost-state treatment.

---
### Specifying schemes

XCALibre.jl flow solvers offer considerable flexibility to users for defining discretisation schemes. Each solved field takes its own; `default` serves every field without an entry, `schemes = (U = Schemes(divergence=LUST()), default = Schemes(divergence=Upwind()))`, and `solvers` takes a `default` in the same way. An entry nothing reads is an error, so a misspelt or misplaced field never goes unnoticed, and a `divergence` given to a field that is not convected is warned about. The pressure equation of a `Compressible` flow convects `p`: from Mach numbers of about 0.7, use `p = Schemes(divergence=Upwind())`.

Some algorithms need another default for one of their fields. There, what the case leaves out, the whole entry or one keyword of `Schemes`, takes the default of the algorithm, also where the case has a `default` entry; what the entry of the field gives is always used:

| Algorithm | Field | Default |
|:-------|:-------|:------------|
| `VOFPISO`, `DriftFluxPISO` | `alpha` | `divergence=Bounded(TVD(VanLeer()))` |
| `DriftFluxPISO` | `Ur`, the drift velocity | `divergence=TVD(VanLeer())` |
| `FilmPISO` | `h` | `divergence=LUST()` |
| `FilmPISO` | `p_gas`, the gas pressure on the film | `gradient=LeastSquares()` |

The schemes are provided as a `NamedTuple` where each keyword corresponds to the fields being solved, e.g. (U = ..., p = ..., k = ..., <field> = ...). To facilitate this process, the [`Schemes`](@ref) function is provided. Used without any inputs `Schemes` uses the default values provided (see details below).

```@docs; canonical=false
Schemes
```

For example, below we set the schemes for the  `U` and `p` fields. Notice that in the first case the schemes will take their default values (entry for `p`). In the case of `U`, we are only changing the setting for the divergence scheme to `Upwind`.

```@example case1
using XCALibre

schemes = (
    p = Schemes(), # no input provided (will use defaults)
    U = Schemes(divergence = Upwind(), gradient=Midpoint(), limiter=MFaceBased()),
)
HTML("") # hide
```

## Linear solvers
---

The solver of each field is one of the following

- `Bicgstab()` is a general purpose linear solver. Works well with non-symmetric matrices e.g. for `U`.
- `Cg()` is particular strong with symmetric matrices e.g to solve the pressure equation.
- `Gmres()` is a general solver, restarted every 30 iterations. We have found it works best on the CPU backend.
- `Cgs()` is a variant of `Bicgstab()`, faster where it converges smoothly and less robust.
- `Richardson()` repeats the preconditioner without Krylov acceleration. With `AMG(...)` it is a standalone multigrid solve.

`Cg()` and `Bicgstab()` are iterations of XCALibre.jl (on distributed meshes with `Jacobi()`; see the page on distributed simulations for the others), which do all the work on a cell that one pass over the mesh allows; `Cgs()` and `Gmres()` of a serial mesh are those of [Krylov.jl](https://github.com/JuliaSmoothOptimizers/Krylov.jl). The components of a vector share one matrix, and with `Jacobi()` they are solved together, for one pass over the matrix in place of one each. Every component keeps step lengths and a stopping test of its own, so the solution is the one of separate solves.

`solver` is always the outer iteration and `preconditioner` the method, including multigrid: AMG-preconditioned CG is `solver = Cg(), preconditioner = AMG()`. An entry without them takes what suits its equation: `Cg()` with `AMG()` for an elliptic one (diffusion with no time derivative, as the pressure of an incompressible flow), whose multigrid iteration count hardly grows with the mesh, `Cg()` with `Jacobi()` for another symmetric one, and `Bicgstab()` with `Jacobi()` otherwise.

Every linear solve stops when ‖D⁻¹(b − Ax)‖₂ ≤ `atol` + `rtol`·‖D⁻¹(b − Ax₀)‖₂, where D is the absolute diagonal of A and x₀ the field before the solve, whatever the solver, preconditioner, precision (`MixedF32`, `MixedF16`) or backend (`AMG`, PETSc on distributed meshes). D⁻¹(b − Ax) is the correction one Jacobi step would make, so `atol` is in the units of the field (e.g. Pa for pressure) and does not depend on how the equation is scaled; changing the preconditioner does not change what `atol` and `rtol` mean. With `Jacobi()` the solve is the usual Jacobi-preconditioned one. With other preconditioners `Bicgstab()`, `Cgs()` and `Gmres()` scale by D⁻¹ on the left and apply the preconditioner on the right, and `Cg()` checks D⁻¹r each iteration. PETSc solves on distributed meshes follow the same rule: `Jacobi()` monitors D⁻¹r directly; `Bicgstab()` and `Gmres()` solve the row-scaled system, with AMG preconditioners (`AMG(...)`, `BoomerAMG()`) still built from A (the scaled matrix is applied on the fly, so no second copy is stored); `Cg()` and `Cgs()` with other preconditioners form D⁻¹r only once PETSc's own norm predicts the target is near, which costs a few extra matrix products per solve.

`Bicgstab()` and `Cgs()` break down when the residual becomes orthogonal to their shadow vector, which can happen when the initial residual is nonzero in a few cells only and the matrix couples them one way (upwind convection). Such a solve goes on with a fixed, dense shadow vector; if it breaks down again, it ends there and a warning is printed. Solves by PETSc continue from the last iterate instead, which restarts BiCGStab with the current residual as the shadow vector.

A linear solve that stops without meeting its `atol` or `rtol` prints a warning naming the method, the equation (its label where PETSc solves it, e.g. `[p]`, else the vector component), why it stopped, the number of iterations and the final residual norm, next to the tolerances, e.g.

```
┌ Warning: Cg solve [p] did not converge in 1000 iterations (KSP_DIVERGED_ITS): ‖D⁻¹(b - Ax)‖₂ = 3.1e-7, atol = 1.0e-7, rtol = 0.0 (shown at most 10 times per equation)
```

This covers every solve path: the serial solvers (e.g. `maximum number of iterations exceeded`), `AMG`, mixed precision (`MixedF32`, `MixedF16`) and PETSc, where every negative `KSPConvergedReason` is reported (iteration limit, divergence, breakdown, indefinite preconditioner, NaN). Every path reports ‖D⁻¹(b − Ax)‖₂ of the returned solution. When a mixed-precision solve refines its correction (`rtol` below what the low precision attains), the warning is given when the refinement ends without meeting `rtol`, with ‖D⁻¹(b − Ax)‖₂ in full precision, and not for the individual corrections. Each equation shows at most 10 such warnings; on a distributed mesh rank 0 prints them.

For more information on these methods you can review the excellent documentation provided by the [Krylov.jl](https://github.com/JuliaSmoothOptimizers/Krylov.jl) team. 

XCALibre.jl provides the `SolverSetup` convenience function for setting solvers. See details below. 

```@docs; canonical=false
SolverSetup
```

### Preconditioners 

XCALibre.jl offers a range of preconditioners which are subtypes of the abstract type `PreconditionerType`, exploring its subtypes we can find a list of the currently available preconditioners: 

```@repl
using XCALibre # hide
using AbstractTrees # hide
# import Main.subtypes as subtypes # hide
    using InteractiveUtils # hide
AbstractTrees.children(d::DataType) = Main.subtypes(d) # hide
print_tree(PreconditionerType) # hide
```

!!! note

    Only the `Jacobi`, `NormDiagonal` and `AMG` preconditioners have GPU ready implementations. At present these have the most robust implementation and they can be used with both CPU and GPU backends. The other preconditioners can only be used on the CPU. Notice that on our tests the `LDL` preconditioner only works when paired with the `Gmres()` on the CPU. Also notice that the implementations for `DILU` (experimental), `IC0GPU` and `ILU0GPU` (NVIDIA only), should be considered experimental. Work on improving the offering of preconditioners is ongoing.

!!! warning

    Internally the storage for sparse matrices was moved to the CSR format. Thus, temporarily, we have removed support for `LDL` and `ILU0` preconditioners while we work on CSR compatible implementations. 

#### Where each preconditioner runs

The same `SolverSetup` runs on every solve path. Where a preconditioner is not available, a named substitute runs instead and a warning is printed once; where nothing suitable exists, the run stops before solving with a message saying what to use. The serial columns apply to an ordinary mesh, the last one to a distributed mesh, where PETSc solves except as stated.

| `preconditioner` | serial | serial `MixedF32()` | serial `MixedF16()` | distributed |
|---|---|---|---|---|
| `Jacobi()` | runs | runs | runs | runs as in serial with `Cg()` and `Bicgstab()`, else by PETSc (`jacobi`) |
| `NormDiagonal()` | runs | runs | error: Jacobi only | substitute: Jacobi |
| `DILU()`, `ILU0GPU()` | runs | runs | error: Jacobi only | substitute: per-rank block ILU(0) |
| `IC0GPU()` | runs | runs | error: Jacobi only | substitute: per-rank block ICC(0) |
| `AMG(...)` | runs (native AMG) | runs: coarse levels stored in Float32 | error | runs as PETSc's `gamg`, same settings; error for settings GAMG cannot express, such as `RugeStuben()` |
| `BoomerAMG()` | error: needs PETSc, see below | error | error | runs (`hypre`) |

The outer iteration has its own limits: the native AMG runs with `Cg()`, `Bicgstab()` or `Richardson()`; serial and mixed-precision solves with `Cg()`, `Cgs()`, `Bicgstab()` or `Gmres()`; PETSc with all five. A substitute takes the default settings of the method it stands for. On a distributed mesh `petsc_options` can name any other PETSc preconditioner.

Choose the algorithm, not the solve path: `AMG(...)` runs natively on a serial mesh and as PETSc's GAMG on a distributed one, with the same settings. `BoomerAMG()` always runs hypre through PETSc; on a serial mesh call `distribute(mesh)` first. `GAMG()` is deprecated in favour of `AMG(...)`.



Below an example is provided in context. Here, we are setting solvers for both the velocity field `U` and the pressure field `p` and packing them into a `NamedTuple` "solvers". The `Jacobi` preconditioner is used in both solvers. Notice that preconditioners are specified with an instance of their type i.e. `Jacobi()`. Internally, the preconditioner instance is used for dispatch. This tupple will then be passed on to create the final `Configuration` object.

```@example case2
using XCALibre

solvers = (
    U = SolverSetup(
        solver      = Bicgstab(),
        relax       = 0.7,
        rtol = 1e-4,
        atol = 1e-10
    ),
    p = SolverSetup(
        solver      = Cg(),
        relax       = 0.7,
        rtol = 1e-4,
        atol = 1e-10
    )
)
HTML("") # hide
```

### Mixed-precision linear solves

Most of the time spent in a Krylov solve goes into reading the matrix and vectors from memory, so storing them with fewer bytes per value makes each iteration faster. The `precision` keyword of `SolverSetup` selects how each linear system is solved:

- `FullPrecision()` (default): the system is solved in the mesh's float type.
- `MixedF32()`: the full-precision residual `r = b - Ax` is formed, the correction `A d = r` is solved with the matrix, vectors and preconditioner in `Float32`, and `x + d` is formed in full precision. Fields and residuals keep full accuracy. Works on CPUs and GPUs with any serial preconditioner, and on distributed meshes through PETSc's `Float32` library.
- `MixedF16()`: as `MixedF32()` with the off-diagonal matrix entries stored in `Float16` (the Krylov vectors stay in `Float32`). Serial meshes and the `Jacobi` preconditioner only.

A single low-precision solve can reduce the residual only so far (about `1e-5` with `Float32`, `1e-3` with `Float16`). When `rtol` asks for more, the correction is repeated within the same solve until the full-precision residual meets `rtol`, so tight tolerances, as used in transient runs, are honoured; loose tolerances, as typical in steady runs, take a single correction and no extra work.

When it helps: solves limited by memory bandwidth, i.e. large meshes, and in particular GPUs, whose `Float64` throughput is often a small fraction of their `Float32` throughput. `MixedF16()` benefits only hardware with native `Float16` arithmetic (GPUs); on CPUs it is slower than `MixedF32()`. When it does not: small meshes that fit in cache, solves dominated by the preconditioner setup, and very ill-conditioned systems whose corrections need many refinements. Meshes whose neighbouring cells sit far apart in memory gain less, since reading scattered values costs the same whatever their size; reordering the mesh with [`reorder_mesh!`](@ref) addresses that.

```julia
solvers = (
    U = SolverSetup(solver=Bicgstab(), relax=0.7,
        rtol=1e-3, precision=MixedF32()),
    p = SolverSetup(solver=Cg(), relax=0.3,
        rtol=1e-3, precision=MixedF32())
)
```

```@docs; canonical=false
FullPrecision
MixedF32
MixedF16
```

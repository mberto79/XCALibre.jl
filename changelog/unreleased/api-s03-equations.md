* added: `Equation(description; name, mesh, bcs, schemes, solver, runtime, ...)` binds a transport equation once (schemes, boundary conditions, solver settings, preconditioner, storage); `solve!(eqn)` and `solve!(eqn, source)` assemble and solve it and return `SolveStats`. See `?Equation` and the contributor guide.
* added: Relaxation modes `DiagonalDominance()`, `Implicit()` and `Explicit()` with `relax!(eqn)`; `correctors=` runs the non-orthogonal passes of a pressure equation inside `solve!`.
* added: The `ViscousStress(μ, U)` term: the implicit Laplacian and the explicit transpose part of the viscous stress.
* added: `grad`, `face` and `div` descriptions bound with `Bindings` and `bind!`; identical gradient requests bind to one object.
* changed: All solvers and the turbulence and energy models solve through `Equation`/`solve!`; CPU and MPI results are bit-identical.
* changed: One residual pass instead of two before a CG or BiCGStab solve without a smoother.
* fixed: Convection in compressible pressure, multiphase momentum, `KOmegaLKE` and `KEquation` applies the deferred correction of second-order schemes such as `LinearUpwind()`; before, it used upwind values.
* removed: `get_flux(eqn, i)` and `get_source(eqn, i)`, which read a term or source by position; keep the field you pass to the term.

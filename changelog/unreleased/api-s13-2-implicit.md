* added: Multi-stage implicit time schemes `TRBDF2()`, `ESDIRK3()` and `ESDIRK4()` (second, third and fourth order) for `PISO`, `CPISO`, `Coupled` and transient `HeatConduction`.
* added: `Adaptive(tolerance=...)` holds the estimated error of a time step under a multi-stage scheme; a step above it is taken again with a smaller Δt.
* added: `Godunov(time_stepping=Implicit())` solves the conserved state at the new time under `Euler()`, `BDF2()`, `TRBDF2()`, `ESDIRK3()` or `ESDIRK4()`, with its linear solver in `solvers.W`.
* added: An `Equation` of a `StateField` without an `integrator` is solved with `solve!`, one linearised step per call; a flux of your own gives its `state_jacobian`.
* added: `Coupled()` solves velocity and pressure of steady and transient incompressible flow together, in a number of Krylov iterations that does not grow with the mesh.

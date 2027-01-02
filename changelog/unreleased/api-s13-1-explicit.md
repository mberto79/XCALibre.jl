* added: Explicit equations: `Equation(...; integrator=RK2())` has no matrix, and `advance!(eqn)` takes its time step in stages (`FEuler`, `RK2`, `SSPRK3`, `RK3` to `RK5`).
* added: `residual!(R, eqn)` evaluates an equation at its current values without assembling a matrix.
* added: `System(u_eqn, p_eqn; solver)` solves several scalar equations as one block matrix; `Implicit(term)` marks a term on another unknown, and `Explicit(term)` keeps a term on the right-hand side.
* changed: A term of an equation states `face_coeffs`, `cell_coeffs` and `face_flux` in place of `scheme!`, `scheme_source!` and `scheme_face_source!`.
* changed: CPU results of some incompressible cases change by up to 1e-14 relative, from a different fused multiply-add order.
* fixed: Sums over the faces of a cell (`div!`, explicit fluxes) no longer allocate memory per cell on the CPU.
* added: `StateField` advances several fields as one unknown, with the flux terms `InviscidFlux` and `ViscousFlux` of a compressible gas; `Godunov` solves one such equation.
* added: `Godunov(reconstruction=...)` takes any convection scheme; `MUSCL(VanLeer())` is `TVD(VanLeer())`.
* fixed: `Robin`, `InletOutlet` and `RotatingWall` conditions work with `Godunov`, and a heat flow through a `Slip` patch is kept.
* fixed: Reading a large 2D mesh takes time proportional to its cells, no longer to their square.
* fixed: The `convergence` of `rho`, `rhoU` or `rhoE` in `solvers` ends a steady `Godunov` run; it had no effect.

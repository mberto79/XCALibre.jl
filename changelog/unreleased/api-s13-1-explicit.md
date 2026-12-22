* added: Explicit equations: `Equation(...; integrator=RK2())` has no matrix, and `advance!(eqn)` takes its time step in stages (`FEuler`, `RK2`, `SSPRK3`, `RK3` to `RK5`).
* added: `residual!(R, eqn)` evaluates an equation at its current values without assembling a matrix.
* changed: A term of an equation states `face_coeffs`, `cell_coeffs` and `face_flux` in place of `scheme!`, `scheme_source!` and `scheme_face_source!`.
* changed: CPU results of some incompressible cases change by up to 1e-14 relative, from a different fused multiply-add order.
* fixed: Sums over the faces of a cell (`div!`, explicit fluxes) no longer allocate memory per cell on the CPU.

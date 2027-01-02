* added: `Courant()` monitor of the maximum and volume-mean Courant numbers of each criterion, read from the time-step control; on by default in transient runs with output.
* changed: `Courant()` given in a run that computes no Courant numbers (steady, or explicit at a fixed `dt`) is an error.
* added: `petsc_options=(all=..., U=..., k=..., he=...)` reaches every equation by name, including model equations (`k`, `omega`, `he`). An unknown name is an error when the simulation binds.
* added: `surface_sum!(...; boundary=nothing)` leaves out boundary faces; `boundary=f` sums boundary faces with their own function.
* added: `with_launch(f, backend, workgroup)` runs `f` with a backend and workgroup; `extent_along(mesh, n)` in `Mesh`.
* changed: `Adaptive(...)` is now the adaptive time-step mode itself, with fields `initial`, `max_courant`, `max_alpha_courant`, `min_shrink` and `max_grow`; a custom time-step mode reads them by these names.
* changed: The time scheme is set once per case with `Configuration(time=...)`, or with `Equation(...; time=...)` for an equation bound alone; `Schemes(time=...)` now raises an error.
* changed: Courant-criterion and time-step-limit methods take no configuration: `courant_rate!(rate, criterion, model)`, `max_time_step(limit, model)`, `update_dt!(ctrl, mode, model, iteration)`, `TimeStepControl(criteria, model; mode, dt)`.
* changed: Boundary values are converted to the mesh precision by `convert_value(E, value)` (replaces `adapt_value`); `RotatingWall` checks and normalises its axis when constructed.
* changed: Solve, discretise and gradient functions take no `config` or `hardware` argument; the backend is the one of the arrays.
* changed: `Simulation(region, algorithm; launch=...)` takes the launch settings (was `hardware=`), held in `sim.launch`; `Equation(...; clock=..., time=...)` replaces `runtime=`.
* changed: `XCALibre.Testing.TestBackend(name, backend; comm)` takes a backend (was a `Hardware`).
* changed: `Godunov`, the film model and the boundary conditions are written as framework operations; results change at round-off only (≤1e-11 relative, 3e-9 in one compressible case).
* changed: Multiphase functions renamed: `drift_velocity!` (was `compute_Ur!`), `interface_normal!` (was `nhat_prep!`), `drift_stress_divergence!` (was `div_slip_outer!`).
* removed: `Hardware`, the `runtime`, `hardware` and `postprocess` fields of `Configuration`, `AdaptiveTimeStepping`, `adapt_value`, `launch_config` and `Testing.backend_hardware`.
* fixed: LES filter width on a distributed 3D mesh no longer depends on whether a rank holds a face of the `Empty` patch.
* fixed: The wall heat flux of a `FixedHeatFlux` wall was zero (it is now taken from the energy condition); the Godunov wall heat flux on periodic faces.
* fixed: The Godunov acoustic Courant rate includes boundary faces, so local time steps at boundary cells are no longer too large.

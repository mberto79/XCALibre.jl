* breaking: `Physics(; time, domain, flow, material, turbulence, energy, sources, models)` describes the physics with parameters only; the `Simulation` allocates the fields at bind (`declare`).
* breaking: flows `Incompressible()`, `WeaklyCompressible()`, `Compressible()`, `VOF(; gravity)`, `DriftFlux(; diameter, gravity)`, `EFM(; sigma, beta, theta_m, gravity, ...)`; solids and fluids at rest give none.
* breaking: materials `Newtonian(; nu|mu, rho)`, `IdealGas(; cp, gamma, nu|mu=Sutherland(...), kappa=PrandtlNumber(Pr))`, `ConductingSolid(; rho, cp, kappa)`, `TwoPhaseMixture(; sigma, phase1=..., phase2=...)`.
* breaking: turbulence and energy models are given plain (`KOmega()`, `SensibleEnthalpy(Tref=...)`); laminar when `turbulence` is omitted with a flow.
* added: `SensibleEnthalpy(T_limits=(Tmin, Tmax))` and `InternalEnergy(T_limits=...)` clamp the temperature after each energy solve (today `solvers.he.limit`).
* added: `structure=` and per-phase `turbulence`/`energy` are reserved: `Physics` refuses them with a message.
* changed: `VOFPISO(cAlpha=...)` holds the interface compression; `Godunov()` and `SIMPLE_MRF()` accept the flows they solve.
* changed: the 0.7 `Physics(fluid=..., solid=..., momentum=...)` is translated into the description until the cutover removes it.
* breaking: `Configuration(; algorithm, schemes, solvers, boundaries, initial, time)`; `Simulation(model, config; runtime, output, monitors, checkpoint, restart, directory, backend, workgroup)` creates the fields at bind.
* added: `initial = (U = v, p = 0.0, ...)` takes numbers, vectors, functions `x -> ...` of the cell centre, `Box(lo, hi; inside)`, `Sphere(centre, r; inside)`, `PotentialFlow()`; `initialise!(sim, :U, f)` after bind.
* added: `Runtime(iterations=...)`, `Runtime(dt=..., end_time=...)`, `Adaptive(initial=..., max_courant=...)`; `Output(every=...)` exported, `output=nothing` writes no fields.
* added: `Periodic(:top, :bottom)` declares a periodic pair in `boundaries`; `RotatingZone(:name; omega, axis, origin, radius_outer)` in `sources.U` selects `SIMPLE_MRF()`.
* changed: the backend is the mesh's; `backend=CPU(static=true)` and `workgroup=` override it (default `AutoTune()`).
* changed: `Configuration(time=Euler())` sets the time scheme of every field; default `Euler()` when transient, `SteadyState()` when steady.
* changed: giving `he` in `initial` is an error: the energy model fills it from `T`.

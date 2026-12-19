* breaking: `Physics(; time, domain, flow, material, turbulence, energy, sources, models)` describes the physics with parameters only; the `Simulation` allocates the fields at bind (`declare`).
* breaking: flows `Incompressible()`, `WeaklyCompressible()`, `Compressible()`, `VOF(; gravity)`, `DriftFlux(; diameter, gravity)`, `EFM(; sigma, beta, theta_m, gravity, ...)`; solids and fluids at rest give none.
* breaking: materials `Newtonian(; nu|mu, rho)`, `IdealGas(; cp, gamma, nu|mu=Sutherland(...), kappa=PrandtlNumber(Pr))`, `ConductingSolid(; rho, cp, kappa)`, `TwoPhaseMixture(; sigma, phase1=..., phase2=...)`.
* breaking: turbulence and energy models are given plain (`KOmega()`, `SensibleEnthalpy(Tref=...)`); laminar when `turbulence` is omitted with a flow.
* added: `SensibleEnthalpy(T_limits=(Tmin, Tmax))` and `InternalEnergy(T_limits=...)` clamp the temperature after each energy solve (replaces `solvers.he.limit`).
* added: `structure=` and per-phase `turbulence`/`energy` are reserved: `Physics` refuses them with a message.
* changed: `VOFPISO(cAlpha=...)` holds the interface compression; `Godunov()` and `SIMPLE_MRF()` accept the flows they solve.
* changed: the 0.7 `Physics(fluid=..., solid=..., momentum=...)` is translated into the description until the cutover removes it.
* breaking: `Configuration(; algorithm, schemes, solvers, boundaries, initial, time)`; `Simulation(model, config; runtime, output, monitors, checkpoint, restart, directory, backend, workgroup)` creates the fields at bind.
* added: `initial = (U = v, p = 0.0, ...)` takes numbers, vectors, functions `x -> ...` of the cell centre, `Box(lo, hi; inside)`, `Sphere(centre, r; inside)`, `PotentialFlow()`; `initialise!(sim, :U, f)` after bind.
* added: `Runtime(iterations=...)`, `Runtime(dt=..., end_time=...)`, `Adaptive(initial=..., max_courant=...)`; `Output(every=...)` exported, `output=nothing` writes no fields.
* added: `Periodic(:top, :bottom)` declares a periodic pair in `boundaries`; `RotatingZone(:name; omega, axis, origin, radius_outer)` in `sources.U` selects `SIMPLE_MRF()`.
* changed: the backend is the mesh's; `backend=CPU(static=true)` and `workgroup=` override it (default `AutoTune()`).
* changed: `Configuration(time=Euler())` sets the time scheme of every field; default `Euler()` when transient, `SteadyState()` when steady.
* changed: a transient case solves every field in time; in 0.7 a field whose `Schemes` gave no `time` ran steady inside a `Transient()` case.
* changed: giving `he` in `initial` is an error: the energy model fills it from `T`.
* breaking: `FixedTemperature(:wall, T)` takes the temperature only; `cp`, `gamma` come from the material and `Tref` from the energy model (`Enthalpy`, `IEnergy` go).
* fixed: an `InternalEnergy` run's `FixedTemperature` gives the internal energy `cv (T - Tref)`; the enthalpy converter gave `cp (T - Tref)`.
* breaking: `KOmegaSST()` and `KOmegaLKE()` take no `walls=`: the wall distance is to the `Wall` patches of `U`.
* breaking: `update_user_boundary!` and `bc.ID`, `bc.IDs_range` go: a BC with patch data defines `prepare!`; use `patch_index(bc)`, `patch_faces(bc)`.
* breaking: `CrankNicolson()` has no off-centring coefficient; `BDF2()` damps.
* breaking: the `transpose_stress` option goes: every momentum equation carries the full viscous stress.
* changed: the driver sets the next time step after each step (`end_step!`); `ModelLoop` recomputes model `max_dt` limits every step.
* added: `Every(n, model)` is refused at bind when the model's equations have a time derivative.
* breaking: the film solver no longer returns a `courant` history; the Courant numbers are reported by the run log.
* changed: `Qcriterion` evaluates Q at the nodes by default (`location=AtNode()`), written as point data; `location=AtCell()` keeps the cell values.
* changed: monitors take the field by name and `every=`: `FieldAverage(:U)` (name `U_mean`), `FieldRMS(:p)` (`p_rms`), `ReynoldsStress()`, `Qcriterion()`, `Probe(:p, [x, y, z])`.
* fixed: a monitor of a constant (`FieldAverage(:nu)`) says the field is constant instead of raising a MethodError.
* breaking: field output goes to `results/` by default (`Output(directory=...)`); transient VTK files are named by time (`time_0.0125.vtu`), steady ones by iteration.
* breaking: `VTK()` writes binary `.vtu` by default; `VTK(binary=false)` writes ASCII.
* breaking: a probe writes `postProcessing/<name>.csv` like the other monitors.
* breaking: binding over the `log.txt` or `case.json` of another run is an error unless `overwrite=true` or `restart=` continues it.
* breaking: the residual reported for an iteration (`sim.log`, `residuals.csv`, convergence) is the initial residual of its first solve, not its last (PISO correctors, outer loops); a steady run may stop at another iteration.
* added: two monitors of one name are refused at bind; a monitor of a constant, node or face field gives an error naming it.
* added: units with `using Unitful`: every input with a dimension (materials, flows, energy, sources, boundary and initial values, `Runtime` times, schedules, monitor references) is converted to SI when `Simulation` binds, and mesh `unit=u"mm"` when the mesh is read; a wrong dimension names the input. Bare numbers stay SI; temperatures given both ways warn.
* added: `Simulation(...; strict_units=true)` makes a bare number for an input with a dimension an error (zero allowed, but for an absolute temperature).
* added: `RotatingWall(patch; omega, centre, axis)` takes the angular velocity in rad/s (or `100u"rpm"`); `rpm=` stays, a number.
* breaking: `Godunov(; flux=Rusanov(), reconstruction=Upwind(), time_stepping=FEuler())` holds its schemes (0.7 `schemes=(flux=..., ...)`); `forces=` goes: use a `Forces` monitor.
* changed: every declared field is written but constants and face fields; `he` and a variable `rho` are now in the output files.
* breaking: `SIMPLE_MRF` no longer writes the polar velocity `Up` and the zone `mask`.
* breaking: `HeatConduction` takes per-field `schemes=(T=...,)` and `solvers=(T=...,)` like the other algorithms.
* breaking: `wall_shear_stress(sim, patch)` gives the wall traction on the patch faces (a `PatchField`); `pressure_force`, `viscous_force` and `wall_shear_stress(patch, model, config)` go: use `forces(sim, patch)` and a `Forces` monitor.
* breaking: `XCALibre.Testing` cases (`conduction_case`, `cavity_case`, `model_case`) return `(model, config, keywords)`; `bound(case; kw...)` makes their `Simulation`.
* breaking: the run log names the solved fields (`p_rgh` in VOF runs, `he`, no `Uz` in 2D) and ends at convergence; the Godunov `rho_rel`, `rhoU_rel`, `rhoE_rel` series go.
* breaking: `stress_tensor` goes; an initial value function takes the cell centre as one vector (`x -> ...`) and may return a vector for a vector field.
* added: `docs/src/migration_0.8.md` (old to new forms) and `scripts/migrate_0.8.jl`, which rewrites a 0.7 case script and lists the forms to edit by hand.
* breaking: the 0.7 forms are removed: `Fluid`, `Solid`, `Momentum`, `Viscosity`, `Phase`, `Gravity`, `RANS{...}`, `LES{...}`, `Energy{...}`, `Enthalpy`, `IEnergy`, `simple!`/`piso!`/`cpiso!`/`csimple!`/`laplace!`/`godunov!`, `run!(model, config)`, `assign`, `construct_periodic`, `setField_*`, `potential_flow!`, `boundary_average`, `limit_gradient!`, `interpolate_upwind!`, `interpolate_vanleer!`, the `Physics` keywords `fluid`/`solid`/`momentum`, `Configuration(runtime=..., hardware=..., postprocess=...)`, `Probe(field, mesh; location)`, `Runtime(time_step=..., write_interval=...)`, `VOF(sigma, cAlpha)`, `simple_MRF!` and the tags `SupersonicFlow`, `Incompressible_MRF`, `Multiphase`, `SutherlandViscosity`, `ConstantViscosity`. Each raises an error naming its 0.8 form (`Uniform` and `NonUniform` are simply undefined).
* breaking: `Hardware` is no longer exported (give `backend` and `workgroup` to `Simulation`); `AdaptiveTimeStepping` neither (give `dt = Adaptive(...)`); `total_volume(region)` and the monitors' `every=` replace `total_volume(mesh, config)` and `update_interval=`; `wall_distance!(model, config)` goes (wall distances come with the turbulence models).
* changed: the viscous work of `SensibleEnthalpy` is the work of the momentum stress term as the momentum equation binds it, each face flux once in its owner's orientation: it now includes the `Corrected()` non-orthogonal part and the momentum's cell viscosity (results change by about 1e-8 relative). The tensor `div!` goes.
* breaking: `change(model, :time, Transient())` goes: `Configuration(initial = FromSimulation(sim))` starts a new case (a transient run, say) from the fields of a finished simulation on the same mesh.
* breaking: schemes are instances: `Schemes(divergence=Linear)` (a type), `laplacian=Linear`, `limiter=nothing`, `FaceBased(mesh)`, `BoundedUpwind()` and `LimitedLinearUpwind()` raise an error naming `Linear()`, `Corrected()`, `NoLimiter()`, `FaceBased()`, `Bounded(Upwind())` and `Limited(LinearUpwind())`; `Schemes()` defaults to `time=SteadyState()`.
* breaking: `Divergence{Upwind}(flux, φ)` goes: give the scheme as an instance; `multiphase!` and `filmModel!` go (`VOFPISO()`, `FilmPISO()`).
* breaking: `SolverSetup(limit=(Tmin, Tmax))` for `he` is an error: the energy model clamps the temperature (`SensibleEnthalpy(T_limits=...)`).
* changed: a monitor given a field object instead of its name (`FieldAverage(U)`) is an error naming the name form.

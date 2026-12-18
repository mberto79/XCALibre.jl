```@meta
EditURL = "https://github.com/mberto79/XCALibre.jl/blob/master/CHANGELOG.md"
```

# Release notes

The format used for this `changelog` is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html). Notice that until the package reaches version `v1.0.0` minor releases are likely to be `breaking`. Starting from version `v0.3.1` breaking changes will be recorded here. 

## Unreleased

### Added
* `check_mesh(mesh)` prints and returns the size, patches and quality figures of a mesh, with hints for bad volumes, high non-orthogonality and likely unit errors; also on distributed meshes.
* `launch!`, `foreach_cell` and `foreach_face` run a kernel or a function on every cell or face, on CPU and GPU, without passing the mesh to the kernel.
* `value_type(x)` gives the floating-point type of a mesh, field or array.
* Schemes are given as instances, `Schemes(divergence=LinearUpwind(), laplacian=Corrected(), limiter=FaceBased())`; types such as `Upwind` are still accepted.
* `Bounded(s)` bounds any convection scheme; `Bounded(Upwind())` is `BoundedUpwind()`.
* `Limited(s)` keeps the face value of any convection scheme between the upwind and downwind values; `LimitedLinearUpwind()` is `Limited(LinearUpwind())`.
* A convection scheme is a type with `face_weights` and, optionally, `face_correction`; `check_scheme` names a missing method. See `?ConvectionScheme`.
* Bound gradients, `Grad(φ; mesh, scheme, limiter, bcs)`, with `grad!(∇φ)` (computes, then limits) and `limit!(∇φ)`.
* `FaceView(φ; mesh, bcs)` with `interpolate!` and `flux!`, and `Div(flux; mesh)` with `div!`.
* `XCALibre.Testing`: meshes built in memory (`test_mesh_2d`, `test_mesh_3d`), conformance tests for convection schemes (`test_scheme`) and the coding rules of the CI (`check_conventions`).
* `Equation(description; name, mesh, bcs, schemes, solver, runtime, ...)` binds a transport equation once (schemes, boundary conditions, solver settings, preconditioner, storage); `solve!(eqn)` and `solve!(eqn, source)` assemble and solve it and return `SolveStats`. See `?Equation` and the contributor guide.
* Relaxation modes `DiagonalDominance()`, `Implicit()` and `Explicit()` with `relax!(eqn)`; `correctors=` runs the non-orthogonal passes of a pressure equation inside `solve!`.
* The `ViscousStress(μ, U)` term: the implicit Laplacian and the explicit transpose part of the viscous stress.
* `grad`, `face` and `div` descriptions bound with `Bindings` and `bind!`; identical gradient requests bind to one object.
* `Simulation(model, config; ...)` binds a case without running it; `run!(sim)` runs it, or `start_run!`, `step!(sim; dt)` and `finish!` drive it step by step.
* `sim.status`, `sim.log` (every linear solve, by equation) and `run_summary(sim)` describe a run.
* Run log: a report line every `Runtime(report=Iterations(n))` or `TimeInterval(t)`, `log.txt` with a header and a footer, and `residuals.csv` with one row per step.
* Clean stops: Ctrl-C, a `STOP` file, `stop_at=WallTime(...)`, `stop_when=Converged()` (steady default) or `Diverged(...)`, and `end_time=`; a `WRITE` file writes the fields. All ranks stop together.
* A non-finite residual stops the run with status `:non_finite`, names the quantity and the step, and writes the fields to `failed/`.
* `Runtime(outer_loops=n)` repeats the algorithm within a time step for every transient solver, as `cpiso!(...; outer_loops)` did.
* Algorithms `SIMPLE()`, `SIMPLEC()`, `PISO()`, `CSIMPLE()`, `CPISO()` and `HeatConduction()`; `run!(model, config; algorithm=...)` selects one explicitly.
* `XCALibre.Testing.test_algorithm` with the small cases `cavity_case` and `conduction_case`, and `docs/templates/algorithm_template.jl`, for new algorithms on the driver.
* `update_geometry!(region)` or `update_geometry!(sim)` recomputes mesh geometry and the data derived from it after the points move; serial meshes of any float type.
* `rebind!(sim, domain)` binds the algorithm of a simulation again on its domain (new domains and field maps come with topology changes).
* `Simulation(region, algorithm; runtime, options, transient, outer_loops, ...)` binds an algorithm to a `Region` (name, domain, clock, fields, numerics, models); `Simulation(model, config; ...)` builds one from today's inputs.
* `CSIMPLEC()` algorithm (`csimple!(...; consistent=true)`).
* `max_outer_loops(::Type{<:AbstractAlgorithm})` declares how many outer loops per time step an algorithm supports; binding with more raises an `ArgumentError`.
* `check_conventions` rule `periodic`: solver and model code reaches periodic face pairs through `connection_loop!`, `face_term!` and the connected interpolations, not by naming periodic types.
* `interpolate!(φf, φ, scheme, flux, bcs[, time]; grad)` gives face values of any convection scheme, periodic pairs included.
* Convection scheme `TVD(limiter)`, ``\phi_f = \phi_U + \psi(r)(\phi_D - \phi_U)/2`` with the ratio of `Limited`; the limiters `VanLeer`, `MinMod`, `Superbee` (exported as before, now subtypes of the new `FluxLimiter`) serve `TVD` and `MUSCL`.
* `SolveStats.final_residual` and `sim.log.<name>.final_residual`: the scaled residual after each linear solve, normalised as `initial_residual`, on every solver path.
* schedules `AtIteration(n)` and `AtTime(t)` beside `Iterations(n)` and `TimeInterval(t)`; `Runtime(report=TimeInterval(t))` now reports at multiples of `t`.
* `AbstractMonitor` contract (`setup`, `update!`, `row`, `outputs`, `finish!`, `checkpoint_state`/`restore_state!`) with driver-kept schedules, series files `postProcessing/<name>.csv` and `XCALibre.Testing.test_monitor`.
* `allreduce(region, op, x)`, `broadcast(region, x; root=1)` and `is_root(region)`, reductions over ranks for monitors, models and sources.
* `snapshot(sim)` and `restore!(sim, s)`: an in-memory copy of everything a run carries between steps; the steps after `restore!` repeat those after the snapshot.
* `Checkpoint(every, keep)` and `restart = LatestCheckpoint()` or a checkpoint directory, on `Simulation` and `run!(model, config; ...)`: serial runs resume bitwise from OpenFOAM binary checkpoints.
* checkpoints and `restart` on distributed runs (`checkpoints/processor<rank>/<step>/`); `latest` is written once every rank's part is complete.
* `Forces` (several patches, `p_ref`, moment about `point`) and `SurfaceAverage(field, patch; weight=Area()|MassFlux())` monitors; queries `forces(sim, patch)`, `surface_average(sim, field, patch)`, `volume_average(sim, field)`.
* `surface_integral(region, patch, f; weight)`, `patch_faces` and `PatchField`: patch reductions on the device and over ranks, for models, sources, boundary conditions and monitors.
* `transpose(gradU)`, the same lazy transpose as `T(gradU)` (kept until 0.8.0).
* monitors `ForceCoefficients`, `YPlus`, `Courant`, `FlowRate`, `MassBalance`, `MomentumFlux`, `FieldMinMax` and `VolumeAverage`, by field and patch name.
* `stop_when` on a monitor's series: `Converged(monitor, column; window, rtol)` and `Below(monitor, column; tol)`; a tuple stops when every criterion is met (any `Diverged`); the window survives a restart.
* `VTK(binary=true)` writes binary `.vtu`; distributed runs write VTK as one binary piece per rank and a `.pvtu` (2D included).
* VTK output lists its written steps with their times in `results.pvd` (2D ASCII `.vtk`: `results.vtk.series`), so ParaView animates in physical time.
* with adaptive time steps and output every `TimeInterval(dt)`, the step or two before each write time is shortened to land on it.
* a run with output on writes `case.json` (`describe(sim)`: models, settings, fields, versions, backend); `describe(T)` and `XCALibre.components()` list extension points, kinds and contracts.
* a warning when a new run overwrites another run's `log.txt`/`case.json` (not on a restart or a continued run; `overwrite=true` silences it).
* `node(φ)` (bound `NodeView`, `interpolate!`): node values of a cell field, the mean of its cells, across periodic pairs and ranks; written as VTK point data and OpenFOAM point fields.
* `Qcriterion(U; location=AtNode())` evaluates Q at nodes (`AtCell()` default; nodes become the default in 0.8.0, a planned change of results); `MeshLocation`, `AtCell`, `AtNode` exported.
* `FieldAverage`, `FieldRMS`, `ReynoldsStress`, `Qcriterion` and `Probe` take `start`/`stop` as `AtIteration(n)`/`AtTime(t)` and `update_interval` as `Iterations(n)`/`TimeInterval(t)`, as other monitors.
* A time scheme is a type with `ddt_diagonal` and `ddt_source` (and `keeps_rate`); one `Time` operator assembles every scheme. `StepData` carries `history`.
* `BDF2()` time scheme (`Schemes(time=BDF2)`) for `piso!`, `cpiso!` and transient `laplace!`: second order, variable steps, steady state independent of Δt; the remaining algorithms refuse it.
* `NeumannFunction` now applies the face-normal gradient returned by its user function `g(coords, time, index)`, for scalar and vector fields, in every solver.

### Changed
* Installing XCALibre caches the methods of small SIMPLE, PISO and k-omega runs, so the first iteration comes about 2.5 times sooner; precompilation takes about 13 s longer.
* `grad!` exchanges each gradient once on distributed meshes, and tensor fields as one message; laminar SIMPLE needs 6 halo exchanges per iteration instead of 8.
* CPU kernels compile one variant, so the first run after loading is several times faster.
* The CPU result of the explicit viscous-stress term with a cell viscosity changes by up to 1e-10 relative, from a different fused multiply-add order.
* The workgroup size in `Hardware` applies inside `run!` only.
* `initialise!(field, f)` raises an error when `f` captures a mesh or a variable reassigned after capture.
* Gradient limiters no longer take the mesh, `FaceBased()` and `MFaceBased()`; `FaceBased(mesh)` is still accepted.
* Boundary faces of a convection scheme with no boundary code of its own, such as `Bounded(LinearUpwind())`, take upwind values instead of raising a `MethodError`.
* With a pressure limiter, the initial pressure gradient of the `CSIMPLE` solver is limited too.
* Steady solvers pass the iteration number as a floating-point time to boundary-condition functions in gradient and face-value updates.
* Results with `LUST` and second-order schemes differ from 0.7.2 by fused multiply-add rounding, which transient turbulent runs amplify (relative 3e-3 in eddy viscosity after 20 steps).
* All solvers and the turbulence and energy models solve through `Equation`/`solve!`; CPU and MPI results are bit-identical.
* One residual pass instead of two before a CG or BiCGStab solve without a smoother.
* Every solver runs on one driver loop; CPU and MPI results are bit-identical. `run!(model, config)` and the solver functions return the same residual tuples as before.
* Steady runs stop when every solved equation, energy included, meets its `convergence` tolerance (before, `csimple!` did not test energy, and turbulence equations were tested with `<` instead of `<=`).
* The transient `laplace!` time is a running sum of the time steps, as in the other solvers; results are unchanged up to round-off in the time label.
* On a converged steady run the run-time post-processing also sees the last iteration, and the final state is always written at the end of a run.
* Unknown keywords of `run!(model, config; ...)` raise an `ArgumentError` naming the accepted keywords.
* One framework routine computes mesh geometry for every reader (`orient_faces!`, `compute_geometry!`). UNV and OpenFOAM geometry changes by round-off; case results by up to 1.5e-5.
* Gradients, face views, equations and bindings take the region explicitly (`Grad(phi; region, bcs)`, `Equation(...; region)`, `initialise(...; region)`, `on_geometry!(region, f)`); the run-scoped globals are gone.
* A user time-stepping mode sets its step with `set_time_step!(ctrl, dt)` (the `config` argument is gone); the driver passes the step to the equations at the start of each step.
* The first run of a distributed case compiles about 5x faster (`DistributedMesh` is held by reference in every field); results are unchanged.
* `launch!`, `foreach_cell` and `foreach_face` synchronise after each kernel and run on the backend their arguments share; arguments on different backends raise an `ArgumentError`.
* `exchange!(field)` replaces `sync!(field, mesh, config)`. `check_ghosts(field)`, `halo_exchange!(field, halo)` and the distributed field and halo constructors take the backend from the field or mesh.
* `scheme!` methods take `face_gDiff` after `faces`, and `boundary_interpolation!` methods take `faces, cells` before `boundary_cellsID`.
* `run!(model, config)` and `Simulation(model, config)` read restart files and set up output with the launch settings of `config.hardware`.
* Partition files (`.xdm`) are format 2; format 1 files are refused at load with a message to regenerate them with `partition_mesh`.
* `Grad` has no `limited` keyword: `Grad(φ; limiter, raw=∇φ)` limits a copy of the raw gradient `∇φ`. `bcs=Prefilled()` replaces `bcs=nothing` for a face buffer the caller fills.
* A convection scheme that needs a cell gradient (`LinearUpwind()`, `LUSTLU()`, `Limited(s)`) and has none is an `ArgumentError` at bind; before, it warned and dropped to first order.
* `XCALibre.Testing.check_conventions(path; exclude=())` skips the files named in `exclude`; it no longer exempts two files by path itself.
* `he` takes any convection scheme; the kinetic-energy face value is that of h + K less that of h, with jointly limited gradients. Results change with `LimitedLinearUpwind()`, otherwise by round-off.
* `turbulence!` has no `prev` argument. `H!`, `inverse_diagonal!`, `TimeFlux`, `LaggedTerms`, `correct_mass_flux!` and turbulence and `he` `initialise` take the bound `Equation`, whose terms are found by kind.
* `Equation(...; relaxation=nothing)` relaxes neither matrix nor solution, and `Schemes(time=CrankNicolson)` stores `CrankNicolson()`.
* `SolveStats` reports the iterations and convergence each linear solve measured, per component and on every solver path, and every non-orthogonal pressure pass is logged.
* `linsolve!(eqn)` returns `SolveStats`, and `solve!(eqn, source)` is for vector unknowns.
* Algorithms declare time-scheme and distributed support as traits (`supports`, `distributed_ready`), checked when the simulation is built; `check_distributed_support`, `reject_crank_nicolson` and `check_time_schemes` are removed.
* A steady run refuses every time scheme but `SteadyState` with an `ArgumentError` when the simulation is built; before, `Euler` was silently ignored.
* The final-corrector relaxation is an `Equation` setting, `final_relax` (default 1), taken by `relax!(eqn; final=true)`; the `factor` keyword of `relax!` is removed.
* The film momentum pressure force h∇P_L/ρ is an extra source of `solve!`, removed from H as assembled, instead of a hand-written removal (round-off change).
* Momentum face fields have their own buffers, and `momentum.Uf` holds the face velocity of the corrected U at the end of every step, so restarted runs match straight ones.
* Transient PISO and CPISO cases with pressure `relax < 1` on non-orthogonal meshes may need `relax = 1` or `ncorrectors ≥ 1` with the corrected pressure Laplacian.
* `godunov!` limits the MUSCL reconstruction gradients of p and ρ with the `limiter` of `p`; before, they were never limited.
* Linear face values and coefficients on a periodic pair share the interior-face weight; rD, ∇α and drift used the face-distance weight, equal on planar seams, so results change by round-off.
* `ncorrectors > 0` raises an `ArgumentError` for algorithms without non-orthogonal correctors (multiphase, film, Godunov, conduction) instead of being ignored.
* A multiphase case whose periodic shift is not perpendicular to gravity is refused at set-up; both faces of a pair take one g·h, exact only for g ⊥ shift.
* `grad!` of a limited gradient bound over a raw one limits a copy of the raw gradient, which its caller refreshes first; SST computes ∇k and ∇ω once per iteration.
* The solver refreshes ∇U after the velocity correction, so `momentum.Uf` is the corrected face velocity with any turbulence model; turbulence models read ∇U instead of computing it.
* On a 2D mesh a vector unknown is solved and reported for x and y only: two `SolveStats`, no `Uz` log series or column. `run!(model, config)` still returns zero `Uz`.
* `launch!`, `foreach_cell` and `foreach_face` no longer synchronise on a GPU; `wait_device(x)` and `device_time(x)` wait for queued kernels before MPI, raw pointers or timers.
* `FieldAverage`, `FieldRMS`, `ReynoldsStress`, `Qcriterion` and `Probe` are monitors; results and files unchanged. `save_postprocessing` takes `(name, field)` pairs.
* restart from decomposed `OpenFOAM()` output works for every algorithm and logs that its first step is backward Euler; `restart_fields!`, `restart_flux!` and `restart_turbulence!` removed.
* `pressure_force`, `viscous_force` and `boundary_average` are computed by `forces` and `surface_average`; results unchanged.
* `describe` extends `DataAPI.describe` (no clash with DataFrames); `describe(sim)` adds each field's location, solving equation and bounds, prints a summary; `case.json` stores directories relative.
* `FieldAverage`, `FieldRMS`, `ReynoldsStress`, `Qcriterion`, `Probe` allocate when the simulation is built (results in `sim.monitors`, not the constructed object); fields may be named; `Probe` needs no mesh.
* `FieldAverage`, `FieldRMS` and `ReynoldsStress` weight each sample by its time step and update variances by Welford's method: results change with adaptive steps, at round-off otherwise.
* averages take every step of their window; `update_interval` no longer thins their samples (results change when it spans more than one step).
* in `run!(model, config)` transient `start`, `stop` and `update_interval` are flow times checked each step, not step counts from the first time step; `Probe` rows without `start` fall at multiples of `update_interval`.
* steady runs keep `clock.dt` at 1, the weight of an iteration.
* The driver keeps old levels and predicts explicitly read fields at each step start, as algorithms declare in `setup`; `LaggedTerms` and `extrapolate_lagged!` are removed.
* `ddt_correction!(flux, rD, rDf, U_eqn)` replaces `TimeFlux`, `begin_time_flux!`, `time_flux!` and `OldPressure`; old levels come from one store per field (`old(region, φ)`).
* Energy rates dp/dt and d(ρK)/dt read old levels kept by the driver (`rate`, `ddt!`); `TimeRate`, `rate!` and the energy fields `prevP`, `prevRhoK` are removed.
* Steady CSIMPLE and CSIMPLEC no longer add the per-iteration Δ(ρK)/Δt source to the energy equation; converged solutions are unchanged.
* Kernels read the time step from `StepData(clock)`; `Runtime` stays on the host, and custom `scheme!`/`scheme_source!` methods receive `step` in place of `runtime`.
* `discretise!` takes `clock=` in place of `time=`; a standalone `Equation` takes its time step from `runtime`, and a transient term without one is an error.
* `multiphase!` accepts `outer_loops > 1`: every pass starts MULES and the momentum time term from the step-start volume fraction and velocity.
* On Float32 meshes the Euler time term divides the cell volume by a Float32 Δt, so transient Float32 results change at round-off.
* A second `run!(model, config)` under adaptive time stepping starts from the runtime's first time step, not from the last step of the previous run.
* `godunov!` with `LocalTimeStepping` logs as its time step the step of the implicit turbulence terms (`turbulence_dt` rule).
* `Physics` throws an `ArgumentError` when an LES model is combined with `time = Steady()`; LES models need `Transient()`.
* The Jacobi preconditioner, the Jacobi smoother and boundary-condition assembly read each diagonal position from the equation's stored index instead of searching the matrix row.
* `boundary_average` returns the area-weighted mean over the patch, so results change on patches with unequal faces; on a distributed mesh it averages the whole patch.
* An `XCALibreUserFunctor` no longer needs a `steady` field; the field is ignored if present.

### Fixed
* Convection in compressible pressure, multiphase momentum, `KOmegaLKE` and `KEquation` applies the deferred correction of second-order schemes such as `LinearUpwind()`; before, it used upwind values.
* Run-time post-processing (`postprocess=`) is applied by the film and density-based solvers; before, it was ignored.
* The density-based solver stops on a non-finite momentum or energy residual, not only on a non-finite density residual.
* Block-mesher cells are centred at their area centroid, not the vertex average; on skewed cells centres, weights and results change.
* `step!(sim; dt)` sets the time step that the equations use; before, the time terms kept the previous step's `dt`.
* A second `run!(sim)` continues from where the first stopped; before, it reset the clock and the flux.
* `simple_MRF!` passes `petsc_options` to its equations.
* `RotatingFrames2D` and `RotatingFrames3D` run on GPU; on CPU the MRF face flux and the polar velocity change by round-off (about 1e-17 and 2e-16).
* A second `run!(sim)` of a compressible or density-based case continues bit for bit. After `rebind!` or `update_geometry!` the next run starts afresh from the fields, its flux included.
* `boundary_average` runs on a GPU mesh; before, it failed with a scalar-indexing error.
* On a distributed mesh `NutMixingLengthWallFunction` exchanges the wall-cell `nut` it sets; before, ghost cells kept the value without the wall function.
* `solve!` and `assemble!` compute the convection gradient an `Equation` binds with boundary values at the run time; before, time-dependent boundary values entered the face correction at t = 0.
* SIMPLE, CSIMPLE, multiphase and `godunov!` runs set the face ν_t from the initial cells at the start; before, their first steps could read a zero or stale face ν_t.
* `godunov!` starts its diffusive time-step limit from ν + ν_t of the initial cells, not ν alone.
* The multiphase solver and the film model use one face value of rD = V/a_P on each periodic pair; before, each face of a pair took its own cell's value.
* A pressure reference `pref` adds diagonal × `pref` to the right-hand side of cell 1 instead of replacing it; CSIMPLE and CPISO apply it whatever `ncorrectors`.
* The k wall function reads the wall velocity from the face values of ∇U; before, it read `momentum.Uf` as last written (zero in multiphase runs).
* A `Corrected()` Laplacian adds the explicit non-orthogonal correction to the pressure equation in every solve, also with `ncorrectors = 0`, and to the Crank-Nicolson old pressure flux.
* The enthalpy viscous work at a periodic pair uses the Laplacian coefficient of the parent face on both faces, so the pair is conservative on skewed cells.
* Multiphase face terms that difference two cells, the interface normal and the face curvature take the cell across a periodic seam; before, gravity and surface tension vanished there.
* VOF and mixture alpha transport treats a periodic pair as an interior face (upwind, van Leer, compression, MULES, mixture drift), keeping alpha within [0, 1] across the seam.
* The interface and film Courant numbers and the MULES predictor include the flux through boundary faces; before, they skipped open patches and periodic pairs.
* VOF and mixture alpha and drift face values use `TVD(VanLeer())`; the old van Leer ratio lacked the −1 (first order), so their results change.
* Interface and film Courant numbers are ½Σ|F_f|/V, equal to |U|/Δx for uniform flow as the convective one; they were twice that, so adaptive steps they limit double.
* The kinetic-energy gradient of the second-order h + K energy equation crosses periodic seams as h does; it was zero-gradient there, so ∇(h + K) broke at the seam.
* The mixture drift flux −U_r·S α(1−α) takes α upwind by the sign of the drift flux, which transports it, not of the mass flux; mixture results change slightly.
* Laplacian face coefficients of a mesh read from `.xdm`, and of each decomposed part, equal the serial mesh's bit for bit under any Julia flags; results change by round-off.
* The Flux inflow docs example launches its boundary kernel with `launch!`, since the configuration passed to a user boundary no longer carries a workgroup.
* `KOmegaSST` and `KOmegaLKE` build the omega gradient with the omega gradient scheme, not the pressure scheme; results change only where the two schemes differ.
* Examples and the aerofoil optimisation page call `pressure_force`, `viscous_force` and `stress_tensor` with their current signatures.
* `volume_integral`, `weighted_volume_integral`, `volume_average` and `total_volume` sum owned cells over all ranks of a distributed mesh, so distributed results change to the whole-domain value.
* `NeumannFunction` previously ignored its function and acted as a zero-gradient condition.
* `DirichletFunction` with an `XCALibreUserFunctor` whose `steady` field is `true` now writes its boundary face values, so the boundary mass flux matches the prescribed velocity.

### Deprecated
* `xcal_foreach(f, arr, config)`; use `foreach_cell(f, arr)`.
* `Grad{S}(φ)`, `grad!(∇φ, φf, φ, bcs, time, config)`, `limit_gradient!` and `div!(φ, ψf)`; use `Grad(φ; mesh, ...)`, `grad!(∇φ)`, `limit!(∇φ)` and `div!(Div(ψf; mesh))`.
* `interpolate_upwind!(φf, φ, ṁf, config)` and `interpolate_vanleer!(φf, φ, ∇φ, ṁf, config)`; use `interpolate!(φf, φ, Upwind(), ṁf, ())` and `interpolate!(φf, φ, TVD(VanLeer()), ṁf, (); grad=∇φ)`.

### Removed
* The one-element `get_float` and `get_int` arrays of `Mesh2` and `Mesh3`; the float and integer types come from the mesh arrays. Partition files keep their format.
* The `store_mesh` keyword of `ScalarField` and `FaceScalarField`.
* `explicit_relaxation!` is no longer exported; use `relax!`.
* `get_flux(eqn, i)` and `get_source(eqn, i)`, which read a term or source by position; keep the field you pass to the term.
* `xcal_foreach(f, arr, config)` and the `config` forms of `interpolate!`, `update_nueff!`, `flux!`, `inverse_diagonal!`, `H!` and `correct_velocity!`; use `foreach_cell(f, field)` and the forms without `config`.
* `eltype` on fields and the internal `_get_float(mesh)`; `value_type` is the one spelling of the float type of a mesh or field.
* `is_second_order(scheme)` (use `!isempty(requires(scheme))`), the zero-argument `Divergence{S}()` (use `Divergence(S())`) and the generic `Limited{S}()` and `Bounded{S}()` constructors.
* `Src` (use `Source`), `solve_equation!`, `remove_pressure_source!`, `boundary_reference`, `nonorthogonal_solves`, `unwrap_eqn` and `get_source_sign`.
* `final_residual` of `SolveStats` and of the log series (`sim.log.p.final_residual`); it was never measured, and convergence is tested on the initial residual.
* The unused face-velocity argument of `StrainRate(gradU, gradUT, U)`.
* `save_output` and `save_output_polar`: the driver writes the fields each case marks for output; written files are unchanged.
* `runtime_postprocessing!` and `convert_time_to_iterations`; a rerun case now overwrites a probe file instead of appending to it.
* Source files that were never loaded (prototypes, a gmsh reader draft and its grids, an empty file, a superseded LES filter draft).


## Version [v0.7.0](https://github.com/mberto79/XCALibre.jl/releases/tag/v0.7.0) - 2026-11-25

### Added
* `Runtime(time_step=...)` accepts any subtype of `XCALibre.Solve.AbstractTimeStepping` implementing `update_dt!` (and `initial_time_step` unless it has a `dt` field), so solvers can be given new time-stepping modes. [#260](@ref)
* `AMG(...)` with `Bicgstab()` runs on distributed meshes for non-symmetric systems. [#255](@ref)
* `Sweeps(pre, post; grow, max)` for unequal sweeps and more sweeps on coarser levels. [#255](@ref)
* `AMG()` is a preconditioner, `SolverSetup(solver=Cg(), preconditioner=AMG())`, with `Cg()`, `Bicgstab()` or the new `Richardson()`. `AMG()` maps to `GAMG()` on distributed meshes, and `GAMG()`/`BoomerAMG()` to the native AMG on serial ones. [#244](@ref)
* Added `examples/transient_verification/`, six small cases comparing `Euler` with `CrankNicolson` against exact or reference solutions and printing the observed temporal order. [#228](@ref)
* Runtime post-processing (`postprocess`) runs on distributed meshes in `piso!`, `simple!` and `laplace!`, and `laplace!` post-processed scalars are written to OpenFOAM output with zero-gradient patches. [#234](@ref)
* Distributed gate tests share one `mpiexec` session, and rank counts above `XCALIBRE_TEST_MAX_RANKS` (default 2) are skipped. [#225](@ref)
* Added the test grid `test/grids/OF_graded_channel`, a 700-cell 2-D OpenFOAM channel with streamwise grading for transient tests. [#237](@ref)
* The density-based solver `godunov!` runs on distributed meshes with all flux, reconstruction and time-stepping schemes and the `Laminar`, `KOmega` and `KOmegaSST` models. [#222](@ref)
* Added a characteristic far-field treatment in `godunov!` for patches where `U`, `p` and `T` are all `Dirichlet` or `DirichletFunction`, so acoustic waves leave the domain. [#217](@ref)
* Added local pseudo-time stepping `Runtime(time_step=LocalTimeStepping(maxCo, startCo, ramp))` and the Jameson multistage schemes `RK3()`, `RK4()` and `RK5()`, with `rhoU` and `rhoE` residuals and force histories. [#216](@ref)
* Added the `LeastSquares` gradient scheme, selected with `Schemes(gradient=...)`, which is exact for linear fields on skewed meshes; it is off by default. [#215](@ref)
* Added consistent (SIMPLEC) coupling with `run!(model, config; consistent=true)` for `simple!` and `csimple!`; it is off by default. [#147](@ref)
* Added the second-order upwind divergence schemes `LinearUpwind` and `LimitedLinearUpwind`, which keep the matrix diagonally dominant; other equations fall back to `Upwind` with a warning. [#169](@ref)
* `he` can be convected with `LinearUpwind` and `LimitedLinearUpwind`, instead of stopping with an `ArgumentError`. [#207](@ref)
* Added the divergence scheme `LUSTDC`, a deferred-correction form of `LUST` for steady runs that do not converge with `LUST`; `LUST` is unchanged. [#211](@ref)
* Added the divergence scheme `LUSTLU`, an opt-in second-order variant of `LUST` for transient and LES runs; it is not available for `he`. [#213](@ref)
* Added the `Venkatakrishnan` gradient limiter, `Schemes(limiter=Venkatakrishnan(K))`, next to `CellBased`. [#206](@ref)
* Added `reorder_mesh!`, which renumbers cells, faces and nodes for memory locality; it is opt-in and mesh files are not touched. [#188](@ref)
* Added mixed-precision linear solves with `SolverSetup(...; precision=MixedF32())` and `MixedF16()`, which solve corrections in lower precision while the fields stay in full precision. [#189](@ref)
* `activate_multithread(CPU(static=true))` and `first_touch(mesh)` place memory by parallel first touch on NUMA nodes; call `mesh = first_touch(mesh)` before building the model. [#167](@ref), [#190](@ref)
* Added `volume_integral`, `weighted_volume_integral`, `volume_average` and `total_volume` for backend-agnostic volume integration. [#137](@ref)
* Added the `Robin` boundary condition for mixed constraints `a·φ + b·∇φ·n = value`. [#138](@ref)
* Added the `WALE` LES model, `LES{WALE}()`, which also runs on distributed meshes. [#177](@ref)
* `run!` takes a `progress` keyword (default `true`); set `progress=false` to hide the progress bar, e.g. for batch jobs. [#162](@ref)
* Added distributed (MPI) simulation: `distribute` gives each rank its partition from the same serial case setup, with PETSc linear solves and OpenFOAM decomposed output. [#162](@ref)
* Added `partition_mesh` for offline decomposition and `distribute(dir)` to load one part per rank. [#162](@ref)
* Added restart for distributed incompressible runs with `run!(...; restart=...)`, using OpenFOAM binary output. [#162](@ref)
* Added `distribute(FOAMCase(dir))` to read a `decomposePar` case, and `repartition` to rebalance a distributed mesh. [#162](@ref)
* Added `is_root`, which is true on rank 0 and in serial runs. [#162](@ref)
* Added `BoomerAMG` and `GAMG` pressure preconditioners for distributed solves, and `petsc_options` on `run!`. [#162](@ref)
* `BoomerAMG()` takes typed keywords (`threshold`, `coarsen`, `interpolation`, `max_interp`, `aggressive`, `smoother`, `sweeps`, `refresh`). [#255](@ref)
* Distributed solves map `Cgs` to PETSc `cgs`, and `DILU`, `ILU0GPU` and `IC0GPU` to per-rank block ILU(0) or ICC(0) with a warning; `PETSc.set_petscint!(Int32)` selects 32-bit indices. [#162](@ref)
* Distributed GPU runs detect whether MPI is CUDA-aware and stage through host memory with a warning when it is not. [#162](@ref)
* Added the `wall_distance` keyword for `KOmegaSST` and `KOmegaLKE`, with `MeshWave()` (the new default) or `Poisson()`. [#170](@ref)
* Added `div!(phi::VectorField, Γf, tensor, BCs, config)`, the divergence of a cell tensor scaled by a face coefficient, and the lazy `Dev2(A)` tensor. [#168](@ref)

### Changed
* Distributed `Bicgstab()` and `Gmres()` solves with `GAMG()`, `BoomerAMG()` or `IC0GPU()` no longer store a second, scaled copy of the matrix, lowering peak memory; the scaled matrix is applied on the fly. [#250](@ref)
* All transient solvers set their time step through one shared time-step control; each solver supplies only its Courant criteria and time-step limits. [#260](@ref)
* With `AdaptiveTimeStepping` the `SupersonicFlow` solver now grows its time step by at most `maxGrow` per iteration; it still never exceeds the CFL limit. [#260](@ref)
* `LocalTimeStepping` with a solver other than the `SupersonicFlow` solver now throws an `ArgumentError` at start-up. [#260](@ref)
* Steady solvers reject a time-stepping mode with an `ArgumentError` and warn when `time_step` is not an integer. [#260](@ref)
* Writing `runtime.dt` during a run no longer changes the time step; use a time-stepping mode instead. [#260](@ref)
* PETSc.jl compat raised to `0.4.14, 0.5.3`; PETSc.jl 0.5 releases before 0.5.3 lack the `check` keyword the distributed solver passes to `solve!`. [#259](@ref)
* `AMG(Pairwise())` keeps transfers between levels as aggregate lists instead of sparse matrices, on every backend. [#256](@ref)
* `Pairwise()` pairs equal couplings across faces facing z, then y, then x, whatever the cell numbering. [#256](@ref)
* On a GPU, `NativeAMG(coarse=Smoothed(...))` and `Iterative(...)` no longer factorise the coarsest level on the host at build. [#256](@ref)
* On a distributed mesh, a non-default `Pairwise(merges)` is now reported once as unused by GAMG. [#256](@ref)
* On a distributed mesh `AMG(...)` runs as PETSc's GAMG with its settings translated; settings GAMG cannot express stop the run. [#255](@ref)
* `BoomerAMG()` always runs hypre through PETSc; on a serial mesh it errors and points to `distribute(mesh)`. [#255](@ref)
* With an AMG preconditioner, equations no longer build an unused second preconditioner; `itmax` defaults to 1000 for every solver. [#244](@ref)
* The residual of each field is evaluated on its value before the linear solve, so residual histories no longer depend on the linear solver, its precision or tolerances, or on serial, distributed or GPU runs. Histories shift by one iteration, and a field that starts at zero reports the unnormalised Σ|b - Ax| on its first iteration. [#243](@ref)
* `atol` and `rtol` mean the same on every linear-solve path: each solve stops when the Jacobi correction ‖D⁻¹(b − Ax)‖₂ ≤ `atol` + `rtol`·‖D⁻¹(b − Ax₀)‖₂, so `atol` is in the field's units whatever the solver, preconditioner, precision or backend, and warnings print that norm. Jacobi solves keep their tolerances; `Cg()` stops tighter than before (it used √(rᵀD⁻¹r)), `Gmres()` restarts every 30 iterations, and PETSc adds `atol` and `rtol` instead of taking their maximum. [#245](@ref)
* The CI and documentation workflows cancel superseded pull request runs and queue runs for `main` and tags. [#202](@ref)
* The explicit viscous stress and `div!` of cell tensors run faster on GPUs, with unchanged results. [#187](@ref)
* `xcal_foreach` on `CPU(static=true)` uses fixed chunks matching the threaded SpMV and vector operations. [#167](@ref)
* Threaded loops start their chunk tasks as a tree, which speeds up many-thread solves; results are unchanged. [#191](@ref)
* `activate_multithread(backend::CPU)` defaults `nthreads` to 1 (was `Threads.nthreads()`), as Krylov vector operations use Julia threads rather than BLAS. [#162](@ref)
* The multiphase and thin-film solvers no longer print an `@time` summary of their iteration loop. [#162](@ref)
* `run!` with a negative `write_interval` builds no output writer, reducing run start-up cost. [#162](@ref)
* Kernels compile once for any mesh size, patch count or rank count. [#162](@ref)
* The minimum supported Julia version is 1.10, and CI runs on Julia 1.10 and 1.13. [#162](@ref), [#165](@ref)
* Distributed VTK output stops with an error; OpenFOAM fields carry `dimensions` entries. [#162](@ref)
* `Mesh2` and `Mesh3` store each property as its own array field; `mesh.cells`, `mesh.faces` and `mesh.nodes` still index as before. [#162](@ref)
* Custom `@define_boundary` bodies and `scheme!` methods receive `cells` and `faces` arrays instead of one `cell` and `face`. [#162](@ref)
* Discretisation kernels receive equation terms and arrays without the mesh, reducing GPU per-thread memory. [#162](@ref)
* On the CPU, Krylov vector operations, SpMV and Jacobi run on Julia threads over a fixed row split. [#162](@ref)
* Periodic boundary conditions keep an `Int32` mesh's equation matrix at `Int32`. [#162](@ref)
* The AMG hierarchy uses the index type of the equation matrix. [#162](@ref)
* Global cell and face ids of distributed meshes are `Int64`. [#162](@ref)
* The explicit viscous stress takes boundary-face gradients from the boundary condition. [#181](@ref), [#186](@ref)
* `AMG()` defaults to `Pairwise()` coarsening and `refresh=5` (was `SmoothAggregation()` and `coarse_refresh_interval=1`). [#255](@ref)
* `Pairwise()` defaults to `merges=2`; the deprecated `Geometric()` keeps 1. [#256](@ref)
* `NativeAMG(fuse=n)` counts the coarse levels applied through the finer matrix; the deprecated `fuse_levels=n` maps to `fuse=n-1`. [#256](@ref)
* `NativeAMG(fuse)` with a coarsening other than `Pairwise()`, or a smoother other than `Jacobi()` or `Chebyshev()`, now throws. [#256](@ref)
* `potential_flow!` starts from rest by default (`from_rest=true`); `from_rest=false` keeps the previous behaviour. [#182](@ref)
* `KOmegaSST` and `KOmegaLKE` default to the `MeshWave()` wall distance, changing their results; `wall_distance=Poisson()` restores the previous method. [#170](@ref)
* PETSc.jl 0.4.14 and 0.5 are both supported, resolved by Julia version. [#165](@ref)
* Results change by design with the corrected mass flux of runs with `ncorrectors > 0` [#199](@ref), transient `piso!`, `cpiso!` and `multiphase!` [#225](@ref), compressible viscous heating [#194](@ref), `KOmegaLKE` production [#172](@ref), and the explicit viscous stress [#180](@ref).
* Turbulence models on `Float32` meshes compute in `Float32`, so their results change. [#176](@ref)

### Fixed
* The boundary face `delta`, and with it the wall-function distance `wall_normal_distance`, is the distance from the owner cell centre to the nearest point of the face, set once when the mesh geometry is built by `FOAM3D_mesh`, `UNV3D_mesh`, `UNV2D_mesh` and the 2D block mesher. It equals `(Cf - C)·n` when the normal from the cell centre meets the face, and on skewed near-wall cells it no longer collapses towards zero, which made `y+` vanish and the wall value of `omega` grow by orders of magnitude. [#247](@ref)
* `UNV2D_mesh` cell centres are the area centroids of the cells, and the face `delta`, `e` and interpolation weights are computed from these final centres. Previously the face geometry was built from the vertex-average centres, which were then replaced by a perimeter-weighted average, so the stored face geometry did not match the cell centres on triangular and irregular cells. [#251](@ref)
* `viscous_force` and `wall_shear_stress` integrate the boundary viscous stress the momentum equation applies, `-ρ ν_eff (∇U + ∇Uᵀ - ⅔ tr(∇U) I)⋅n` with the boundary-face velocity gradient, instead of its tangential normal-gradient part only. The transposed and normal stress terms now enter the reported forces, which therefore change; zero-gradient patches report the force of their transposed stress, while `Slip` and `Symmetry` patches still report none. [#249](@ref)
* The film solver no longer fails when a post-processing start time is given. [#260](@ref)
* The `SupersonicFlow` solver no longer fails on GPU with a fixed time step; the time step is copied to the host once before the time loop. [#258](@ref)
* `AMG()` as the preconditioner of a vector equation (momentum) no longer fails on a serial mesh. [#255](@ref)
* Float32 `GAMG()` on distributed matrices above 2^24 + 1 global rows now stops at solver construction with an error naming `FullPrecision()`, instead of failing inside PETSc setup. [#254](@ref)
* Every dependency now has a `[compat]` entry, including the standard libraries `LinearAlgebra`, `Logging`, `Printf` and `SparseArrays`, as the General registry requires. [#242](@ref)
* Documentation: the release notes link to the correct repository, and `Robin`, `volume_integral`, `weighted_volume_integral`, `volume_average` and `total_volume` are now documented. [#242](@ref)
* `ConstantViscosity` is initialised correctly and its test is registered in the suite. [#204](@ref)
* Distributed linear solves with PETSc.jl 0.5 no longer print its own convergence warning next to the XCALibre.jl one; unconverged solves warn once. [#205](@ref)
* Tests: `test/distributed/test_perf.jl` now checks the correct halo-exchange budget and converged solves, and runs in the two-rank gate session [#240](@ref)
* Distributed linear solves that stop without meeting `atol` or `rtol` now warn with the method, equation, reason and residual, at most 10 times per equation; converged solves print nothing. [#239](@ref)
* Linear solves with `Bicgstab()` or `Cgs()` no longer return NaN on breakdown; a broken-down solve is repeated from its initial guess with a fixed shadow vector, and warns if it breaks down again. [#238](@ref)
* Results no longer change from run to run with thread scheduling: boundary-face contributions are summed per owner cell in face order, so two identical runs on the same thread count are bit for bit identical. [#232](@ref)
* `bounding_box(mesh)` is a reduction over the mesh nodes returning `SVector`s, and the `Empty` distance is the node extent along the patch normal, fixing crashes and wrong LES filter widths. [#233](@ref)
* The thin-film solver (`Momentum{EFM}`, `filmModel!`) now gives a steady state that does not depend on the time step, with prescribed inflow fluxes honoured exactly. [#231](@ref)
* `Qcriterion` now honours its `start`, `stop` and `update_interval` keywords, computing Q only inside its window. [#229](@ref)
* The Laplace example and tests pass `Schemes(...)` and `SolverSetup(...)` directly instead of a named tuple. [#235](@ref)
* The kinetic-energy face interpolation of the enthalpy equation works on KernelAbstractions 0.9.25 and later, as the compat range allows. [#236](@ref)
* `viscous_force` and `wall_shear_stress` work on `DirichletFunction`, `RotatingWall` and zero-gradient patches, and `viscous_force`, `wall_shear_stress` and `stress_tensor` take a `time` keyword. [#230](@ref)
* The explicit viscous stress and viscous work use the boundary-face velocity gradient of every velocity condition, and periodic faces are treated conservatively. [#227](@ref)
* `CrankNicolson` is now the second-order trapezoidal rule inside `Time`, with `CrankNicolson(ψ)` setting the off-centring; it raises an `ArgumentError` in `multiphase!`, `filmModel!`, `godunov!` and steady solvers. Euler and steady results are unchanged. [#226](@ref)
* The periodic face-flux correction uses the face coefficient of the periodic Laplacian, so continuity holds where the partner cell is also a neighbour; other periodic incompressible results are unchanged. [#226](@ref)
* Transient `piso!`, `cpiso!` and `multiphase!` runs reach the same steady state for different time steps, with a bounded blend of the old face flux. Euler results change slightly; temporal order is unchanged. [#225](@ref)
* `godunov!` with `LocalTimeStepping` compiles on GPUs, as `turbulence_dt` is now a singleton type; the `:min`, `:mean` and `:max` inputs are unchanged. [#218](@ref)
* `pressure_force` and `viscous_force` return the whole-patch force on every rank of a distributed mesh. [#219](@ref)
* Ghost cells of bounded turbulence fields hold the owners' values on distributed meshes, as they are exchanged after clipping. [#220](@ref)
* `output=OpenFOAM()` writes fields without their own boundary conditions, such as `rho` and `y`, with zero-gradient patches. [#221](@ref)
* `viscous_force` and the `forces=` history of `godunov!` return zero viscous force on `Slip` and `Symmetry` patches. [#223](@ref)
* `godunov!` runs the `KOmega`, `KOmegaSST` and `LKE` RANS models, which previously failed at initialisation. [#214](@ref)
* Documentation: the numerical setup page no longer shows the divergence-scheme text in the navigation bar, and describes the `SupersonicFlow` options. [#209](@ref).
* `godunov!` defaults `reconstruction` to `Upwind()` when it is not given. [#210](@ref).
* Fixed the `Smagorinsky`, `WALE` and `KEquation` LES models failing on GPUs with "Scalar indexing is disallowed". [#212](@ref)
* Fixed the sensible-enthalpy equation creating total enthalpy when `he` uses a scheme other than `Upwind` or `BoundedUpwind`; schemes without a defined face value raise an `ArgumentError`. [#203](@ref)
* Fixed the face mass flux of `simple!`, `piso!`, `csimple!`, `cpiso!`, the MRF `simple!` and `potential_flow!` not conserving mass when `ncorrectors > 0`; results of such runs change. [#199](@ref)
* Fixed the viscous work of the sensible-enthalpy equation of `csimple!` and `cpiso!` creating energy in wall cells. [#198](@ref)
* Fixed the `examples/2D_cylinder_heated.jl` example failing with `UndefKeywordError`, as `cp` is now supplied. [#200](@ref)
* Fixed continued runs not retracing the uninterrupted run, as the last face mass flux is now reused. [#196](@ref)
* Fixed the distributed continuation test failing under multithreading; residual histories are compared to 1e-5. [#201](@ref)
* Fixed the face mass flux of `csimple!` and `cpiso!` for `Compressible` fluids differing from the flux the pressure equation balances. [#195](@ref)
* Fixed the sensible-enthalpy equation of `csimple!` and `cpiso!` counting viscous heating twice. [#194](@ref)
* Fixed compressible solvers evaluating energy boundary values at the wrong time. [#192](@ref)
* Fixed `FOAM3D_mesh` failing on meshes whose neighbour list pads boundary faces with `-1`. [#193](@ref)
* Fixed the explicit viscous stress destabilising turbulent runs on skewed near-wall cells; turbulent results change slightly. [#180](@ref)
* Fixed the incompressible momentum equation missing the `dev2` part of the viscous stress, now included as an explicit source. [#168](@ref)
* Fixed warm-started serial `Bicgstab` solves degrading as steady runs converge. [#166](@ref)
* Fixed `bound!` giving schedule-dependent results, now deterministic on every backend. [#174](@ref)
* Fixed the `KOmegaLKE` diffusion terms, which now include the intermittency factor and use boundary values of the fields. [#173](@ref)
* Fixed the `KOmegaLKE` production term, now the double contraction of the velocity gradient; results in flows with shear and strain change. [#172](@ref)
* Fixed `Neumann` `Laplacian{Linear}` ignoring the sign of the Laplacian term. [#164](@ref)
* Fixed CPU linear solves failing when called inside threaded loops or concurrent tasks. [#162](@ref)
* Fixed `AutoTune()` launches over an empty range failing. [#162](@ref)
* Fixed distributed runs hanging when one rank fails; the error is now raised on every rank. [#162](@ref)
* Fixed `distribute(reader; dir)` silently reusing another mesh's parts; `key` repartitions when it differs. [#162](@ref)
* Fixed mesh readers failing or writing out of bounds on connectivity overflow; the error asks for `integer_type=Int64`. [#162](@ref)
* Fixed an intermittent segmentation fault in distributed GPU runs. [#162](@ref)
* Fixed turbulence models computing in Float64 on Float32 meshes, which now use the mesh float type. [#176](@ref)
* Fixed wall functions using the floored boundary distance; they now use `wall_normal_distance`. [#183](@ref)
* Fixed the AMG zero-allocation coarse-solve test failing intermittently. [#185](@ref)

### Breaking
* `Runtime` no longer takes `adaptive`; the time-stepping mode is passed as `time_step`: an integer (steady), a number (fixed time step), `AdaptiveTimeStepping(dt=..., maxCo=...)` or `LocalTimeStepping(...)`. `AdaptiveTimeStepping` now requires the initial time step `dt`. [#260](@ref)
* `AMG(coarse_storage=Float32)` is now `SolverSetup(precision=MixedF32())`. [#255](@ref)
* `setField_Box!`, `setField_Circle2D!`, `setField_Sphere3D!` and `setField_Expression!` take a required `config` keyword and run on CPU and GPU. [#137](@ref)
* Hand-written boundary-condition functors and `scheme!` methods take `cells` and `faces` and must index them. [#162](@ref)
* The `Mesh2` and `Mesh3` type parameters changed, so code dispatching on them must be updated; `mesh.cell_nsign` is `Int8`. [#162](@ref)
* `MPI` and `Metis` are hard dependencies. [#162](@ref)
* Mesh readers default to `integer_type=Int32`; meshes exceeding 2^31 need `integer_type=Int64`. [#162](@ref)

### Deprecated
* `AMG(coarsening; smoother, sweeps, coarsest, refresh, native=NativeAMG(coarse, scale_correction, fuse))` replaces `pre_sweeps`, `post_sweeps`, `max_coarse_rows`, `coarse_refresh_interval`, `coarse_solve` and `fuse_levels`. Old keywords still work, with a warning. [#255](@ref)
* AMG types renamed: `Pairwise`, `SmoothedAggregation`, `Jacobi(weight)`, `Chebyshev`, `GaussSeidel`, `SymGaussSeidel`, `SOR`, `SSOR`, `Direct`, `Smoothed`, `Iterative`. Old names still work, with a warning. [#255](@ref)
* `GAMG(...)` returns the `AMG(...)` of PETSc's GAMG defaults. [#255](@ref)
* `SolverSetup(solver=AMG(mode=...))` runs as `solver=<mode>, preconditioner=AMG(...)`; `AMGSolver()` is now `Richardson()`. [#244](@ref)

### Removed
* Removed the unused `xmul` and `xmul!` methods. [#162](@ref)


## Version [v0.6.1](https://github.com/mberto79/XCALibre.jl/releases/tag/v0.6.1) - 2026-09-25

### Added
* Added FixedHeatFlux boundary condition [#149](https://github.com/mberto79/XCALibre.jl/issues/149)
* Added AMG-preconditioned stabilized biconjugate gradient for solving non-symmetric equations/ [#150](https://github.com/mberto79/XCALibre.jl/issues/150)
* Added `potential_flow!` to initialise a simulation from a divergence-free potential-flow field. Velocity boundary conditions supply the initial face flux, and velocity-potential boundary conditions are inferred from the pressure boundary conditions: fixed pressure becomes fixed zero potential, periodic patches stay periodic, and every other patch uses zero normal gradient. Supports non-orthogonal correctors through `ncorrectors` [#158](@ref)

### Changed
* 3D mesh geometry is now computed by a single shared routine used by both the UNV3 and OpenFOAM readers, which previously disagreed on cell centroids and volumes for the same mesh [#153](@ref)
* The OpenFOAM writer now preserves a complete existing `constant/polyMesh` instead of overwriting it, so results can be written alongside the original mesh [#153](@ref)
* The OpenFOAM writer compares the point and face counts declared by an existing `constant/polyMesh` with the simulation mesh, and warns and rewrites the mesh files when they disagree [#153](@ref)
* `2D_compression_corner.jl` and `2D_cylinder_transonic_RANS.jl` now use `Slip` on patches that are physically symmetry planes or inviscid walls, replacing `Zerogradient` [#156](@ref)
* `_nonorthogonal_face_correction` now builds the correction from a projected-delta correction vector rather than the over-relaxed `Ef`/`T_hat` decomposition, and `correction_weight` is no longer needed [#158](@ref)
* `CSIMPLE` now relaxes pressure explicitly for `Compressible` fluids, as it already did for `WeaklyCompressible` ones, instead of relaxing the pressure equation implicitly through `irelax`. Relaxation had to move after the mass-flux correction so that the flux is built from the unrelaxed solution, and implicit relaxation cannot be deferred in the same way because it alters the matrix the flux is reconstructed from. Compressible cases converge along a different path and may need their pressure relaxation factor retuned [#158](@ref)
* `2D_bump_NASA_kwSST.jl`, `2D_compression_corner.jl` and `2D_cylinder_transonic_RANS.jl` solver tolerances and relaxation factors retuned for the corrected fluxes [#158](@ref)
* Cached the sparse index maps the assembly writes through. The CSR sparsity pattern is fixed for the life of an equation, so `ScalarEquation` and `VectorEquation` now carry `diag_nz` and `face_nz`, the `nzval` index of the diagonal and of each cell-neighbour coefficient, resolved once at construction instead of searched for on every assembly. Both types gain a type parameter and two fields [#161](@ref)
* Cached the Laplacian face coefficient on the mesh. `Mesh2` and `Mesh3` gain a type parameter and the `face_gDiff` field, derived from the face geometry at construction rather than passed in, and refreshed by `update_face_gDiff!` for readers that fill the geometry afterwards. The internal-face form `norm(((Sf⋅Sf)/(Sf⋅e))*e)/delta` reduces exactly to `area/(|normal⋅e|*delta)`, and boundary faces keep `area/delta`, which is what every `@define_boundary` Laplacian block already uses. A mesh serialised with an earlier version can no longer be loaded and must be regenerated [#161](@ref)
* Turbulence models now build the wall-function accumulators once in `initialise` instead of allocating and zeroing two cell-sized arrays on every outer iteration. The pair is `nothing` when no patch uses a wall function [#161](@ref)
* Threaded the diagonal preconditioner application. `LinearOperators`' `opDiagonal` applies the diagonal with a serial broadcast, once (`Cg`) or twice (`Bicgstab`) per Krylov iteration, and threading it is worth about 6% of every Krylov iteration on the `motorBike` case [#161](@ref)
* The SIMPLE and KOmega flux fields are built without a mesh reference, and their consumers take the mesh from the cell field. A field struct that stores a mesh costs 416 bytes of per-thread local memory (an adapted `Mesh3`) in every GPU kernel whose argument aggregate is not scalarised, which is 13.6% of a `motorBike` GPU run [#161](@ref)
* The KOmega cell and face loops keep the mesh out of the kernel. `xcal_foreach` dispatches on the backend so the GPU path calls the closure directly, where `AcceleratedKernels` passed it to a callee that is not inlined and spilled the captured environment, and both loops bind their fields to their bare storage. The production loop drops from 7112 bytes of stack frame and 11.0 ms per launch to none and 0.20 ms, the viscosity loop from 1840 bytes and 8.86 ms to none and 0.12 ms. On the CPU the `AcceleratedKernels` task partitioning is unchanged. Together with the field change above, `motorBike` runs 500 iterations in 21.0 s against 26.3 s [#161](@ref)
* Removed the unused `kf` and `omegaf` fields from `KOmega`. They were allocated and destructured but never read, and were carried into every kernel that takes the turbulence model [#161](@ref)
* Removed the undocumented `XCALIBRE_AMG_DEVICE_COARSE_SOLVE`, `XCALIBRE_AMG_DEVICE_COARSE_MAXITER` and `XCALIBRE_AMG_DEVICE_COARSE_RTOL` environment variables. They enabled a second, parallel device coarse-solve path that duplicated `coarse_solve = OnDeviceKrylov()` and reached it only with `mode = Cg()`, the one combination the `AMG` constructor rejects because an inner Krylov solve is nonlinear in its right-hand side and breaks the fixed-operator assumption of preconditioned CG. The documented `coarse_solve` keyword is now the only way to choose how the coarsest level is solved, and it is described in the user guide [#159](@ref)
* Removed the `coarse_tmp` scratch vector from `AMGLevel`. It was written only by the removed path, so every level allocated a full-length vector on the device that nothing read [#159](@ref)

### Fixed
* Fixed mesh readers orienting some face normals into their owner cell. The orientation was decided by testing each normal against an estimated cell centre, which lies on the wrong side of a face in skewed or concave cells: 39 cells of a 0.6M-cell and 92 of a 10M-cell snappyHexMesh motorBike mesh did not close (sum of outward face areas up to 52% of the cell surface), and a concave 2D cell got wrong `nsign` entries and a wrong area. Faces are now oriented from each cell's topology (edges traversed in opposite directions by adjacent faces, overall sign from the divergence theorem), which is exact for any closed cell, in `UNV3D_mesh`, `UNV2D_mesh` and `BlockMesher2D`; `FOAM3D_mesh` keeps OpenFOAM's own orientation, which the format defines. `nsign` is now set from ownership in 2D, as in 3D, and 2D cell areas no longer depend on the orientation test. The VTK writer orders polyhedral face nodes from the same orientation instead of its own centre test [#163](@ref)
* Fixed missing density term in set_production! needed for cases with non-unity density [#151](https://github.com/mberto79/XCALibre.jl/issues/151)
* Fixed `wall_shear_stress` to apply the effective viscosity (`nueff`) scaling to the x-component of the shear stress vector - previously only the y and z components were scaled [#152](@ref)
* Fixed OpenFOAM `boundary` file parsing so that patch groups (`inGroups`) no longer corrupt the patch list. The parser is now token based, ignores unknown dictionary entries, and reports malformed files with an `ArgumentError` [#153](@ref)
* Fixed OpenFOAM mesh writer truncating point coordinates to six significant figures, which prevented a written mesh from round-tripping [#153](@ref)
* Fixed `reconstruct!` omitting boundary faces when rebuilding a cell vector from a face-normal flux. The accumulation looped over `cell_faces`, which holds internal faces only. A cell becomes genuinely rank deficient when a direction is spanned by no internal face at all, as on a one cell thick mesh with an `empty` patch: on `OF_pitzDaily` the through-thickness moment is zero for all 12225 cells and the reconstruction returns the zero vector everywhere. Boundary faces now contribute to the least-squares system [#155](@ref)
* Fixed the invertibility test in `reconstruct!` comparing an area-cubed determinant against the absolute tolerance `eps(TF)`. The moments scale with face area, so on a millimetre-scale mesh the determinant of a perfectly conditioned interior cell is already below `eps` (`6.4e-29` on the 1 mm lid-driven cavity) and the reconstruction is silently zeroed everywhere, interior cells included, and at far coarser scales in `Float32`. The test is now scaled by the magnitude of the moments [#155](@ref)
* Fixed `Wall` and `RotatingWall` diffusion imposing only the tangential part of the boundary velocity together with the cell's own normal component, which let the wall-normal velocity float instead of being held at the prescribed value. Both now impose the full boundary velocity, matching `Dirichlet` [#156](@ref)
* Fixed `Slip` contributing nothing to vector diffusion. No `Laplacian{Linear}` method was defined for vector fields, so the unqualified method returned zero coefficients for a slip patch. `Slip` now projects onto the face tangent plane and matches `Symmetry` coefficient for coefficient, and gains the missing `Si` method [#156](@ref)
* Fixed `Slip` `Divergence{BoundedUpwind}` dropping the face-normal component for vector fields [#156](@ref)
* Fixed simulation start-up scaling with the number of boundary patches instead of mesh size. Patch sizes were passed to the `KernelAbstractions` kernel constructor, where they become `StaticSize` type parameters, so every kernel launched once per patch was compiled again for each distinct patch size. On the `motorBike` case (354k cells, 72 patches) the first SIMPLE iteration spent 259 s in compilation, against 51 s for a 1.68M cell case with 6 patches, which presents as the solver hanging after `Starting SIMPLE loops...`. Sizes are now passed at launch through `_dynamic_setup`, so all patches share one compiled kernel and the same first iteration takes 73 s [#158](@ref)
* Fixed wall functions racing on cells that own more than one wall face. `set_production!`, `constrain!` and the mixing-length `correct_nut_wall!` assigned the cell value directly, so with several faces writing the same cell the result depended on which face won, both within a patch and across patches, and varied from run to run. They now sum the contributions of every face that touches the cell and divide by their number, so each face carries equal weight and the result no longer depends on the order the faces are processed in. On the `motorBike` case 3220 of 45454 wall cells own 2 or 3 wall faces; single-face cells are unchanged and residuals are now reproducible run to run [#158](@ref)
* Fixed the mass flux correction using the relaxed pressure field. The pressure equation is solved for the full predicted continuity error, so correcting the flux with a relaxed pressure removes only a fraction of it and leaves a residual imbalance that does not vanish as the solution converges. The flux is now corrected from the unrelaxed solution and relaxation is applied afterwards, to the momentum correction only [#158](@ref)
* Fixed `Wall` and `RotatingWall` `Divergence{BoundedUpwind}` returning a zero source for vector fields. The bounded scheme subtracts `ap` from the diagonal, so a zero source implicitly convects the cell's own velocity through the wall face instead of the prescribed boundary velocity. Both now carry the boundary velocity on the right-hand side [#158](@ref)
* Fixed `set_production!` evaluating the `KWallFunction` production against a hard-coded zero wall velocity, which overpredicts the shear at a moving or rotating wall. The wall velocity is now taken from `Uf` [#158](@ref)
* Fixed the pressure flux at `Extrapolated` pressure patches not being propagated to the boundary mass flux. The patch's Laplacian contribution is assembled from the owner-cell pressure available at assembly time, so once the pressure equation is solved the boundary flux is stale. The correction is now deferred and applied for patches whose velocity boundary condition is pressure-adjustable [#158](@ref)
* Fixed the non-orthogonal face correction being applied to the pressure equation but not to the mass flux, so continuity did not close on non-orthogonal meshes. The correction is now stored per face and subtracted from the mass flux [#158](@ref)

### Breaking
* `assign` now requires every mesh boundary to be assigned exactly once and throws an `ArgumentError` naming any missing or duplicated patch. Previously only the number of boundary conditions was checked, so an assignment that named one patch twice and omitted another was accepted, leaving a patch without a boundary condition [#154](@ref)

### Deprecated
* No functions deprecated

### Removed
+ No functionality has been removed

## Version [v0.6.0](https://github.com/mberto79/XCALibre.jl/releases/tag/v0.6.0) - 2026-07-17

### Added
* Added optional adaptive time stepping based on Courant number control (`AdaptiveTimeStepping`) [#98](@ref)
* Added runtime calculation of Q-criterion [#107](https://github.com/mberto79/XCALibre.jl/issues/107)
* Added explicit Godunov-type compressible solver (`godunov!`) for `Supersonic` flows using Rusanov (local Lax-Friedrichs) and HLLC flux schemes with first and second order spatial reconstruction (MinMod, VanLeer, Superbee limiters) and adaptive CFL-based time stepping. This is the recommended solver for high-speed flows in the range 0.8 < M < 5 approximately [#112](@ref)
* Added experimental incompressible steady MFR solver [#114](@ref)
* Added runtime probe extraction [#115](@ref)
* Added initialisation logic for new Multiphase solver user-level API [#117](@ref)
* New Eulerian Thin Film model solver (2D only) [#120](@ref)
* Added `setField_Expression!` to `SetFields` utility to initialise function-based fields. [#124](@ref)
* Added VanLeer, upwind, and gradient interpolation schemes for scalar and vector face fields [#124](@ref)
* Added multiphase solver (VOF model only) with two supporting functionality tests. [#132](@ref)
* Added mixture model inside multiphase solver with supporting unit and functionality tests. [#136](@ref)
* Extended `initialise!` API with function-based overloads for `ScalarField` and `VectorField`[#135](@ref)
* Pressure-based compressible solvers have been extended to include `SensibleEnthalpy` and `InternalEnergy` formulations. The solver now correctly handles `Compressible` fluids, activating the transonic correction that allows shock capturing for moderate high-speed applications, typically in the range 0.8 < M < 2 [#145](@ref)

### Fixed
* Add implementation of `Periodic` boundaries to handle the implicit source term - fixes operation of models that use `Si` terms [#95](@ref)
* Fixed implementation of implicit boundaries in [#96](@ref) which where missing atomics [#100](@ref)
* Fixed calculation of the residuals to use the relative residual norm, norm(b - Ax)/norm(b), the numerator in this expression was calculated incorrectly previously, giving a 1/sqrt(n) relation (where n is the number of cells in the grid). whilst the operation of the solvers remains the same, user may find that convergence criteria may need to be increased (specially for larger grids)[#102](@ref). Move calculation to scale residuals in [#134](@ref)
* UNV2: Fix calculation of cell volumes and centroid for boundary cells was incorrect and missing boundary face contributions (only for 2D UNV meshes)[#106](@ref)
* Fixed implementation of k-omega LKE transition model and how wall distance field is calculated to ensure it is GPU compatible [#109](@ref)
* Fixed mixed-precision mesh conversion to preserve user-selected integer and floating-point types [#125](@ref)
* Fixed pressure boundary mass-flux correction [#125](@ref)
* Fixed turbulent effective viscosity updates so turbulence models include eddy viscosity again, reverting a regression introduced in [#120](@ref) [#125](@ref)
* Add missing constructor for LES{Laminar} supporting qDNS simulations [#144](@ref)
  
### Changed
* Improved stability of `Periodic` boundaries by making the implementation fully implicit [#96](@ref)
* 4x speed improvement for the method `construct_periodic` [#97](@ref)
* +50x speed improvement for the method `construct_periodic` and also more robust algorithm used [#100](@ref)
* Implementation to correct mass flux uses matrix coefficients directly for better stability when using periodic boundary conditions [#100](@ref)
* New method to enforce matrix symmetry of scalar model equations when the only term is a laplacian [#100](@ref)
* Change calculation of face interpolation weights to use face normal aligned weights, this is more physical than the current method using face-based distances (in preparation for formal support for non-orthogonality correction)[#101](@ref)
* 20x improvement loading and processing 3D UNV mesh files [#106](@ref)
* Updated discretisation, boundary condition, turbulence, solver, and preconditioner paths to avoid unintended `Float64` promotion on `Float32` meshes [#125](@ref)
* FOAM reader has been updated for robustness and speed (~4x faster) [#126](@ref)
* Rewrote `pressure_force` and `viscous_force` as backend-agnostic (CPU/GPU) kernels, changed their signature to `(patch, model, config)`, and corrected the pressure force to scale by reference density only for incompressible (kinematic pressure) flows [#129](@ref)
* Improved calculation of viscous force using wall eddy viscosity and perpendicular cell-to-face distance [#130](@ref)

### Breaking
* Pressure-based compressible solvers (for `WeaklyCompressible` and `Compressible` fluids) have been extended to work with `SensibleEnthalpy` and `InternalEnergy` formulations. Thus, to capture this change, the energy field has been renamed `he` instead of `h` [#145](@ref)

### Deprecated
* No functions deprecated

### Removed
* No functionality has been removed

## Version [v0.5.2](https://github.com/mberto79/XCALibre.jl/releases/tag/v0.5.2) - 2025-01-16

### Added
*  Initial support for mixed precision (UNV meshes only) [#67](@ref)
*  New solver for simulating conduction in solids [#65](@ref)
*  New LES turbulent kinetic energy one equation model (`KEquation`) [#71](@ref)
*  Surface tension model for fluids [#72](@ref)
*  High fidelity viscosity models for H2 and N2 [#72](@ref)
*  High fidelity thermal conductivity models for H2 and N2 [#72](@ref)
*  `SetFields` utility that allows to set a field to desired value within a box / circle / sphere [#73](@ref)
*  Helmholtz Energy equation of state and supporting framework for it for H2 and N2 [#75](@ref)
*  `FieldAverage` and `FieldRMS` of Vector and Scalar fields [#78](https://github.com/mberto79/XCALibre.jl/issues/78)
*  Added `RotatingWall` velocity boundary condition [#81](@ref)
*  Added `KOmegaSST` turbulence model [#82](@ref)
*  Added capability to write out TensorFields to .vtk/vtu including Reynolds Stress Tensor [#84](@ref)
*  Added capablity to write out TensorFields to .vtk/vtu including Reynolds Stress Tensor [#87](@ref)
*  Extended `DirichLetFunction` to accept functions defining boundary condition for `ScalarFields` [#89](@ref)
*  Implemented `CrankNicolson` time scheme (second order implicit-explicit) [#90](@ref)
*  Implementation of a new AMG solver for symmetric matrices [#141](@ref)


### Fixed
* The `UNV3D_mesh` reader has been updated to ensure that the ordering of face nodes is determined in a more robust manner. This resolves some issues when loading a `UNV` mesh that is later used to store simulation results in the `OpenFOAM` format [#64](@ref)
* In the construction of a `Physics` object, the `boundary_map` function returned a `boundary_info` struct which was incorrectly using an abstract type `Integer`. This resulted in a failure to convert a `Physics` object to the cpu and back to the gpu [#67](@ref)
* Fixed calculation of interpolation weights for 2D UNV grids [#68](@ref)
* Added method for boundary interpolation when using `LUST` and `DirichletFunction`[#68](@ref)
* Fixed `boundary_interpolation` for `DirichletFunction` when a function is passed [#79](@ref)
  
### Changed
* The constructors for `ScalarField` and `FaceScalarField` now include a `store_mesh` keyword argument to request a reference of the mesh to be stored (default) or not (setting `store_mesh=false`). This can be used to not include references to the mesh for each field in `VectorFields` and `TensorFields`. This has improved compile times and decreased simulation times (particularly on the GPU - perhaps due to freeing registers used to carry unnecessary type information) [#69](@ref)
* Internally, the calculation of interpolation weights and other geometric properties are calculated using the same function (defined in the `Mesh` module) [#69](@ref)
* The default discretisation for laplacian terms uses the over-relaxed formulation by default. This will have no effect on orthogonal grids, but tends to be more robust in complex geometries at the expense of accuracy, which can be recovered by adding additional orthogonal correction loops (using the key word argument `ncorrectors` in the `run!` function) [#73](@ref)
* Cleaned code for all solvers and improved stability of incompressible solver by removing the update of the mass flow based on the velocity field from the previous iteration. The mass flow is now corrected directly from the latest pressure solution [#76](@ref)
* Improved calculation of wall distance for turbulence models to prevent negative square roots resulting in DomainErrors [#139](@ref)


### Breaking
* No breaking changes

### Deprecated
* No functions deprecated

### Removed
* No functionality has been removed

## Version [v0.5.1](https://github.com/mberto79/XCALibre.jl/releases/tag/v0.5.1) - 2025-07-03

### Added
*  New `Empty` boundary condition allowing 2D simulations with OpenFOAM 2D-compatible grids[#63](@ref)
*  Tests for the `Smagorinsky` LES model have been included [#63](@ref)

### Fixed
* No fixes included
  
### Changed
* Transient simulation results for `VTK` and `VTU` files use the format `time_<iteration>` [#63](@ref)

### Breaking
* No breaking changes

### Deprecated
* No functions deprecated

### Removed
* No functionality has been removed

## Version [v0.5.0](https://github.com/mberto79/XCALibre.jl/releases/tag/v0.5.0) - 2025-06-28

### Added
* New boundary conditions `Extrapolated` and `Zerogradient` have been added. Both assign a zero gradient boundary condition, however, their implementation differs. `Extrapolated` assigns the zero gradient condition semi-implicitly (using the cell centre unknown and the cell centre value from the previous iteration). `Zerogradient` assigns the gradient in the boundary faces explicitly [#61](@ref)
* The workgroup size for the CPU backend can now be automatically chosen when `workgroup=AutoTune()`. This uses a simple ceiling division internally where the number of elements in the kernel are divided by the number of available threads. This results in a small 10% performance gain [#61](@ref)

### Fixed
* Fixed the implementation for the calculation of the wall distance to work on GPUs [#49](@ref)
* The new approach for handling user-provided boundary conditions now allows extracting the wall velocity specified by the user for the `Wall` boundary condition [#61](@ref)

### Changed
* In the calculation of wall function properties the user-provided wall velocity is now used, instead of hard-coded to no-slip [#49](@ref)
* The functions `set_production!`, `set_cell_value!` and `correct_nut_wall!`, in `RANS_functions.jl` have been updated, removing conditional branch used in the generated calling them. Now these functions use multiple dispatch to allow specialising the wall function framework to ease the development of new wall functions [#57](@ref)
* New `NeumannFunction` has been created, mirroring the DirichletFunction, providing a Neumann boundary condition defined with a user-provided struct (a generic framework accepting a function to set the gradient at the boundary is not yet available) [#57](@ref)
- `update_user_boundary` function, extension has been reverted, overwriting the changes made to expose the `ModelEquation` type to it in [#55](@ref)
* User-provided boundary conditions are no longer stored within fields, instead a `NamedTuple` is constructed using the function `assign`, which is passed to solvers using the `Configuration` struct. 
* Configuration setting provided by the user at the top-level API are now stored in predefined structs, instead of using `NamedTuples`, this change should put less pressure on the compiler [#61](@ref)
* Internally, kernel launches have been updated to use a static `NDrange`. This resulted in a 20% speed improvement on GPU backends (only NVidia GPUs tested) [#61](@ref)

### Breaking
* The definition of Krylov solvers in the previous API used types exported directly from `Krylov.jl`. Now solvers are defined using instances of types defined in `XCALibre.jl`. As an example, previously the CG solver was defined using the type `CgSolver` now this solver is defined using the instance `Cg()` where the suffix "Solver" has been dropped. This applies to all previously available solver choices [#60](@ref)
* The Green-Gauss method for calculating the gradient is now `Gauss` which is more descriptive than the previous name `Orthogonal`
* The internals for handling user-provided boundary conditions have been updated in preparation for extending the code for handling multiple regions. Thus, the syntax for assigning boundary conditions has changed. The most noticeable change is the removal of the the `@assign!` macro, replaced by the function `assign`. See the documentation for details [#61](@ref)
* The `set_solver`, `set_hardware` and `set_runtime` top-level functions have been replaced with `SolverSetup`, `Hardware` and `Runtime` structures. This allowed storing user-provided setup information in structs instead of `NamedTuples` to reduce the burden on the compiler [#61](@ref)
* The implementation of the `FixedTemperature` boundary condition has been simplified, resulting in a breaking change. The definition of the boundary condition now requires users to provide an `Enthalphy` model. This interface should make it easier to extend the current implementation to new forms of the energy equation [#61](@ref)

### Deprecated
* No functions deprecated

### Removed
* The functions `set_solver`, `set_runtime`, `set_hardware` and the macro `@assign!` have been removed/replaced [#61](@ref)

## Version [v0.4.2](https://github.com/mberto79/XCALibre.jl/releases/tag/v0.4.2) - 2025-04-02

### Added
* A very simple 2D block mesh generator has been added (not ready for general use as it needs to be documented)[#41](@ref)
* Implementation of `Wall` boundary conditions specialised for `ScalarField` [#45](@ref)
* Simulation results can now be written to `VTK` and `OpenFOAM` formats. The format can be selected using the `output` keyword argument in the `run!` function. The formats available are `VTK()` and `OpenFOAM()` [#47](@ref)

### Fixed
* Fixed the implementation for the calculation of the wall distance [#45](@ref)

### Changed
* In preparation for hybrid RANS/LES models, the object `Turbulence` is now passed to the `TurbulenceModel` object to allow for a more general call of `turbulence!`. This changes the implementation of `turbulence!` for all models slightly [#46](@ref)
* Improved stability on meshes with warped faces by changing how face normals are calculated. XCALibre now uses an area-weighted face normal calculation based on the decomposition of faces into triangles [#47](@ref)
* Removed `VTK` module and moved functionality to a new `IOFormats` module [#47](@ref)
* Internally the function `model2vtk` has been replaced with `save_output` within all solvers. The specialisation for writing `ModelPhysics` models to file has also changed to `save_output`. The arguements pass to this function have also changed, the `name` of the file is not passed to the function, instead, the current runtime variable `time` is required [#47](@ref)
* The `Momentum` object, part of the `ModelPhysics` object, now includes the `FaceScalarField` and `FaveVectorField` in addition to existing fields in preparation for non-uniform boundary definition when using the `OpenFOAM` output format [#47](@ref)

### Breaking
* No breaking changes

### Deprecated
* No functions deprecated

### Removed
* No functionality has been removed

## Version [v0.4.1](https://github.com/mberto79/XCALibre.jl/releases/tag/v0.4.1) - 2025-03-06

### Added
* No new functionality has been added

### Fixed
* Remove fragile precompile statements of the form `var"#*#*"` causing errors in Julia v1.12 [#40](@ref)

### Changed
* In preparation for implementation of hybrid models e.g. DES, the signature of the `turbulence!` function has been updated to use the `AbstractTurbulenceModel` [#39](@ref)
* New semi-implicit implementation for periodic boundary conditions (implicit treatment of laplacian terms)[#40](@ref)

### Breaking
* No breaking changes

### Deprecated
* No functions deprecated

### Removed
* No functionality has been removed

## Version [v0.4.0](https://github.com/mberto79/XCALibre.jl/releases/tag/v0.4.0) - 2025-02-17

### Added
* Implementation of `Symmetry` boundary condition for `ScalarField` types [#30](@ref)
* New macro to help define boundary conditions that will dispatch to `Scalar` or `VectorField` types [#30](@ref)
* Added `eltype` method for both `Scalar` and `VectorField` types to simplify the development of new kernels where type information is needed [#30](@ref)
* New gradient limiters `FaceBased` and `MFaceBased` for limiting gradients based on cell faces, where `MFaceBased` is a multidimensional version, and it is generally recommended over `FaceBased` [#30](@ref)
* Support for INTEL hardware [#32](@ref)

### Fixed
* Calling `JacobiSmoother` now works on the GPU [#30](@ref)
* Implemented `SparseXCSR` as wrapper for `SparseMatrixCSR` on the CPU to resolve display/print errors [#30](@ref)
* The convergence criteria for solvers is used consistently to stop/control simulation runtime [#36](@ref)
* Consistent display of residuals on screen during simulations [#36](@ref)
* Fixed calculation of wall distance and `apply_boundary_conditions!` arguments for `LKE` model [#36](@ref)

### Changed
* The calculation of gradients has been improved by merging computations into a single kernel, improving performance of gradient kernels by around 10-30%, most noticable for vector gradients [#30](@ref)
* Improved calculation of non-orthogonal calculation (more tests are still needed), although tests have proven to be stable [#30](@ref)
* Improved documentation/readme on supported GPU backends/hardware and make users aware of potential `F32` limitation on some hardware

### Breaking
* The top level API for all solvers no longer takes the keyword argument `limit_gradient` for activating gradient limiter. New gradient limiters have been added and can be selected/configured when assigning numerical schemes with the `Schemes` function [#30](@ref)

### Deprecated
* No functions deprecated

### Removed
* No functionality has been removed

## Version [v0.3.3](https://github.com/mberto79/XCALibre.jl/releases/tag/v0.3.3) - 2024-12-24

### Added
* Added experimental support for NVIDIA ILU0 and IC0 preconditioners [#23](@ref)
* Added `JacobiSmoother` that can be used with all linear solvers (improving initial guess) [#23](@ref)
* New function `activate_multithread` is available to set up matrix-vector multiplication in parallel on the CPU
* Initial benchmark added in the documentation

### Fixed
* No fixes

### Changed
* Internally the sparse matrix format has been changed to CSR. This has improved performance by 2x-4x (case dependent)
* Multithreaded sparse matrix vector multiplication is now functional [#23](@ref)
* Precompilation errors on Julia v1.11 addressed by bringing code from `ThreadedSparseCSR.jl` [#24](@ref)
* Update compat entry for `Atomix.jl` to v1.0,0 [#24](@ref)
- `DILU` preconditioner is now implemented to work with sparse matrices in CSR format and uses a hybrid approach (running on CPU) to allow working when using GPU backends (further work needed) [#26](@ref)
* The implementation of RANS models and wall functions has been improved for consistency (resulting in some computational gains). The calculation of `yPlusLam` is only done once when constructing the wall function objects. The calculation of the velocity gradient is now only done within the turbulence model main function (`turbulence!`) [#28](@ref)

### Breaking
* No breaking changes

### Deprecated
* No functions deprecated

### Removed
* The `ILU0` and `LDL` preconditioners has been temporarily removed [#23](@ref)

## Version [v0.3.2](https://github.com/mberto79/XCALibre.jl/releases/tag/v0.3.2) - 2024-11-08

### Added
* Added support for CI testing, Dependabot, and CompatHelper

### Fixed
* Fixed tests for mesh conversion and standardised tolerances for test checks of incompressible solvers [#16](@ref)

### Changed
* No changes

### Breaking
* No breaking changes

### Deprecated
* No functions deprecated

### Removed
* No functionality has been removed

## Version [v0.3.1](https://github.com/mberto79/XCALibre.jl/releases/tag/v0.3.1) - 2024-10-18

### Added
* Vastly improved documentation with new examples provided [#12](@ref)
* Changelog added to record changes more clearly. Record kept in [Release notes](@ref)

### Fixed
* The calculation of gradients can be limited for stability. This functionality can be activated by passing the key work argument `limit_gradient` to the `run!` function. The implementation has been improved for robustness [#12](@ref)
* Removed face information being printed when `Mesh` objects are created to stop printing a `ERROR: Scalar indexing is disallowed` message [#13](@ref)

### Changed
* Master branch protected and requires PRs to push changes

### Breaking
* No breaking changes

### Deprecated
* No functions deprecated

### Removed
* No functionality has been removed

## Version [v0.3.0](https://github.com/mberto79/XCALibre.jl/releases/tag/v0.3.0) - 2024-09-21

* New name - XCALibre.jl - which is now registered in the General Julia registry
* Can do 3D and GPU accelerated simulations
* Can read .unv and OpenFOAM mesh files (3D)
* Can do incompressible and compressible simulations
* RANS and LES models available
* User-provided functions or neural networks for boundary conditions
* Reasonably complete "user" documentation now provided
* Made repository public (in v0.2 the work was kept in a private repository and could only do 2D simulations)
* Tidy up mesh type definitions by @mberto79 in #5
* Adapt code base to work with new mesh format by @mberto79 in [#6](@ref)
* Mesh boundary struct changes PR by @TomMazin in [#7](@ref)
* Mesh boundary struct changes PR fix by @TomMazin in [#8](@ref)


## Version [v0.2.0](https://github.com/mberto79/XCALibre.jl/releases/tag/v0.2.0) - 2023-01-23

* New mesh format and type implemented that are GPU friendly.
* No functionality changes

## Version [v0.1.0](https://github.com/mberto79/XCALibre.jl/releases/tag/v0.1.0) - 2023-01-23

### Initial release

2D implementation of classic incompressible solvers for laminar and turbulent flows:

* Framework for equation definition
* SIMPLE nad PISO algorithms
* Read UNV meshes in 2D
* Capability for RANS models
* Various discretisation schemes available
* Planned extension to 3D and GPU acceleration!

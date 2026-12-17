* changed: `launch!`, `foreach_cell` and `foreach_face` no longer synchronise on a GPU; `wait_device(x)` and `device_time(x)` wait for queued kernels before MPI, raw pointers or timers.
* added: `SolveStats.final_residual` and `sim.log.<name>.final_residual`: the scaled residual after each linear solve, normalised as `initial_residual`, on every solver path.
* added: schedules `AtIteration(n)` and `AtTime(t)` beside `Iterations(n)` and `TimeInterval(t)`; `Runtime(report=TimeInterval(t))` now reports at multiples of `t`.
* removed: `save_output` and `save_output_polar`: the driver writes the fields each case marks for output; written files are unchanged.
* added: `AbstractMonitor` contract (`setup`, `update!`, `row`, `outputs`, `finish!`, `checkpoint_state`/`restore_state!`) with driver-kept schedules, series files `postProcessing/<name>.csv` and `XCALibre.Testing.test_monitor`.
* added: `allreduce(region, op, x)`, `broadcast(region, x; root=1)` and `is_root(region)`, reductions over ranks for monitors, models and sources.
* changed: `FieldAverage`, `FieldRMS`, `ReynoldsStress`, `Qcriterion` and `Probe` are monitors; results and files unchanged. `save_postprocessing` takes `(name, field)` pairs.
* removed: `runtime_postprocessing!` and `convert_time_to_iterations`; a rerun case now overwrites a probe file instead of appending to it.
* added: `snapshot(sim)` and `restore!(sim, s)`: an in-memory copy of everything a run carries between steps; the steps after `restore!` repeat those after the snapshot.
* added: `Checkpoint(every, keep)` and `restart = LatestCheckpoint()` or a checkpoint directory, on `Simulation` and `run!(model, config; ...)`: serial runs resume bitwise from OpenFOAM binary checkpoints.
* added: checkpoints and `restart` on distributed runs (`checkpoints/processor<rank>/<step>/`); `latest` is written once every rank's part is complete.
* changed: restart from decomposed `OpenFOAM()` output works for every algorithm and logs that its first step is backward Euler; `restart_fields!`, `restart_flux!` and `restart_turbulence!` removed.
* added: `Forces` (several patches, `p_ref`, moment about `point`) and `SurfaceAverage(field, patch; weight=Area()|MassFlux())` monitors; queries `forces(sim, patch)`, `surface_average(sim, field, patch)`, `volume_average(sim, field)`.
* added: `surface_integral(region, patch, f; weight)`, `patch_faces` and `PatchField`: patch reductions on the device and over ranks, for models, sources, boundary conditions and monitors.
* added: `transpose(gradU)`, the same lazy transpose as `T(gradU)` (kept until 0.8.0).
* changed: `pressure_force`, `viscous_force` and `boundary_average` are computed by `forces` and `surface_average`; results unchanged.
* added: monitors `ForceCoefficients`, `YPlus`, `Courant`, `FlowRate`, `MassBalance`, `MomentumFlux`, `FieldMinMax` and `VolumeAverage`, by field and patch name.
* added: `stop_when` on a monitor's series: `Converged(monitor, column; window, rtol)` and `Below(monitor, column; tol)`; a tuple stops when every criterion is met (any `Diverged`); the window survives a restart.
* added: `VTK(binary=true)` writes binary `.vtu`; distributed runs write VTK as one binary piece per rank and a `.pvtu` (2D included).
* added: VTK output lists its written steps with their times in `results.pvd` (2D ASCII `.vtk`: `results.vtk.series`), so ParaView animates in physical time.
* added: with adaptive time steps and output every `TimeInterval(dt)`, the step or two before each write time is shortened to land on it.
* added: a run with output on writes `case.json` (`describe(sim)`: models, settings, fields, versions, backend); `describe(T)` and `XCALibre.components()` list extension points, kinds and contracts.
* changed: `describe` extends `DataAPI.describe` (no clash with DataFrames); `describe(sim)` adds each field's location, solving equation and bounds, prints a summary; `case.json` stores directories relative.
* added: a warning when a new run overwrites another run's `log.txt`/`case.json` (not on a restart or a continued run; `overwrite=true` silences it).
* changed: `FieldAverage`, `FieldRMS`, `ReynoldsStress`, `Qcriterion`, `Probe` allocate when the simulation is built (results in `sim.monitors`, not the constructed object); fields may be named; `Probe` needs no mesh.
* added: `node(φ)` (bound `NodeView`, `interpolate!`): node values of a cell field, the cell mean as ParaView, across periodic pairs (serial) and ranks (periodic on ranks refused until 0.8.0); node fields written as VTK point data and OpenFOAM point fields.
* added: `Qcriterion(U; location=AtNode())` evaluates Q at nodes (`AtCell()` default; nodes become the default in 0.8.0, a planned change of results); `MeshLocation`, `AtCell`, `AtNode` exported.

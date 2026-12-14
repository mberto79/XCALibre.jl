* added: `Simulation(model, config; ...)` binds a case without running it; `run!(sim)` runs it, or `start_run!`, `step!(sim; dt)` and `finish!` drive it step by step.
* added: `sim.status`, `sim.log` (every linear solve, by equation) and `run_summary(sim)` describe a run.
* added: Run log: a report line every `Runtime(report=Iterations(n))` or `TimeInterval(t)`, `log.txt` with a header and a footer, and `residuals.csv` with one row per step.
* added: Clean stops: Ctrl-C, a `STOP` file, `stop_at=WallTime(...)`, `stop_when=Converged()` (steady default) or `Diverged(...)`, and `end_time=`; a `WRITE` file writes the fields. All ranks stop together.
* added: A non-finite residual stops the run with status `:non_finite`, names the quantity and the step, and writes the fields to `failed/`.
* added: `Runtime(outer_loops=n)` repeats the algorithm within a time step for every transient solver, as `cpiso!(...; outer_loops)` did.
* added: Algorithms `SIMPLE()`, `SIMPLEC()`, `PISO()`, `CSIMPLE()`, `CPISO()` and `HeatConduction()`; `run!(model, config; algorithm=...)` selects one explicitly.
* changed: Every solver runs on one driver loop; CPU and MPI results are bit-identical. `run!(model, config)` and the solver functions return the same residual tuples as before.
* changed: Steady runs stop when every solved equation, energy included, meets its `convergence` tolerance (before, `csimple!` did not test energy, and turbulence equations were tested with `<` instead of `<=`).
* changed: The transient `laplace!` time is a running sum of the time steps, as in the other solvers; results are unchanged up to round-off in the time label.
* changed: On a converged steady run the run-time post-processing also sees the last iteration, and the final state is always written at the end of a run.
* fixed: Run-time post-processing (`postprocess=`) is applied by the film and density-based solvers; before, it was ignored.
* fixed: The density-based solver stops on a non-finite momentum or energy residual, not only on a non-finite density residual.
* changed: Unknown keywords of `run!(model, config; ...)` raise an `ArgumentError` naming the accepted keywords.
* added: `XCALibre.Testing.test_algorithm` with the small cases `cavity_case` and `conduction_case`, and `docs/templates/algorithm_template.jl`, for new algorithms on the driver.
* changed: One framework routine computes mesh geometry for every reader (`orient_faces!`, `compute_geometry!`). UNV and OpenFOAM geometry changes by round-off; case results by up to 1.5e-5.
* fixed: Block-mesher cells are centred at their area centroid, not the vertex average; on skewed cells centres, weights and results change.
* added: `update_geometry!(region)` or `update_geometry!(sim)` recomputes mesh geometry and the data derived from it after the points move; serial meshes of any float type.
* added: `rebind!(sim, domain)` binds the algorithm of a simulation again on its domain (new domains and field maps come with topology changes).
* added: `Simulation(region, algorithm; runtime, options, transient, outer_loops, ...)` binds an algorithm to a `Region` (name, domain, clock, fields, numerics, models); `Simulation(model, config; ...)` builds one from today's inputs.
* added: `CSIMPLEC()` algorithm (`csimple!(...; consistent=true)`).
* added: `max_outer_loops(::Type{<:AbstractAlgorithm})` declares how many outer loops per time step an algorithm supports; binding with more raises an `ArgumentError`.
* changed: Gradients, face views, equations and bindings take the region explicitly (`Grad(phi; region, bcs)`, `Equation(...; region)`, `initialise(...; region)`, `on_geometry!(region, f)`); the run-scoped globals are gone.
* fixed: `step!(sim; dt)` sets the time step that the equations use; before, the time terms kept the previous step's `dt`.
* fixed: A second `run!(sim)` continues from where the first stopped; before, it reset the clock and the flux.
* fixed: `simple_MRF!` passes `petsc_options` to its equations.
* changed: A user time-stepping mode sets its step with `set_time_step!(ctrl, dt)` (the `config` argument is gone); the driver passes the step to the equations at the start of each step.

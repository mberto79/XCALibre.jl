* changed: `launch!`, `foreach_cell` and `foreach_face` no longer synchronise on a GPU; `wait_device(x)` and `device_time(x)` wait for queued kernels before MPI, raw pointers or timers.
* added: `SolveStats.final_residual` and `sim.log.<name>.final_residual`: the scaled residual after each linear solve, normalised as `initial_residual`, on every solver path.
* added: schedules `AtIteration(n)` and `AtTime(t)` beside `Iterations(n)` and `TimeInterval(t)`; `Runtime(report=TimeInterval(t))` now reports at multiples of `t`.
* removed: `save_output` and `save_output_polar`: the driver writes the fields each case marks for output; written files are unchanged.

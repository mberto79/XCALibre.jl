* changed: `launch!`, `foreach_cell` and `foreach_face` no longer synchronise on a GPU; `wait_device(x)` and `device_time(x)` wait for queued kernels before MPI, raw pointers or timers.
* added: `SolveStats.final_residual` and `sim.log.<name>.final_residual`: the scaled residual after each linear solve, normalised as `initial_residual`, on every solver path.

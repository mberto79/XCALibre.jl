* changed: `FieldAverage`, `FieldRMS` and `ReynoldsStress` weight each sample by its time step and update variances by Welford's method: results change with adaptive steps, at round-off otherwise.
* changed: averages take every step of their window; `update_interval` no longer thins their samples (results change when it spans more than one step).
* changed: in `run!(model, config)` a transient `start`, `stop` and `update_interval` are flow times checked each step (`AtTime`, `TimeInterval`), not step counts from the first time step; without `start`, `Probe` and `Qcriterion` rows fall at multiples of `update_interval`.
* changed: steady runs keep `clock.dt` at 1, the weight of an iteration.
* added: `FieldAverage`, `FieldRMS`, `ReynoldsStress`, `Qcriterion` and `Probe` take `start`/`stop` as `AtIteration(n)`/`AtTime(t)` and `update_interval` as `Iterations(n)`/`TimeInterval(t)`, as other monitors.

* changed: Version 0.8.0. `LocalTimeStepping(max_courant=..., start_courant=...)` names its Courant numbers as `Adaptive` does; `maxCo` and `startCo` give an error naming the new keywords.
* changed: Every algorithm and model runs on a distributed mesh, matching the serial run to round-off: `VOFPISO`, `FilmPISO`, `Godunov` with LES, and the rest; the `distributed_ready` refusal is gone.
* added: `MULES(ψ; region, bcs, bounds, sources)` and `mules!(m, ϕ, ϕL, ϕA)` in Equations: bounded explicit transport with Zalesak's limiter, `LocalExtrema` or fixed bounds, distributed.
* changed: `reconstruct!` exchanges its result; `interpolate!` and face operations fill the ghosts of a `Div` they read; `relax!` is pointwise and exchanges nothing.
* changed: A vector solve exchanges its result in one message after all components; SIMPLE takes 6 exchanges and 3 all-reduces per iteration (was 8 and 3).
* added: A checkpoint restarts on any number of ranks, one included: fields are gathered by global cell and face number (not on a decomposed OpenFOAM mesh).
* removed: `is_distributed_mesh`, unused since operations dispatch on the mesh type.

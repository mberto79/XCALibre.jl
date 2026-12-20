# Transient verification cases

Small transient problems that check the time discretisation: each script runs one case with
`Euler` and with `CrankNicolson` at a sequence of halved time steps, prints the error at the end
time and the observed order log₂(eᵢ/eᵢ₊₁), and leaves them in `results = (; dts, errors, orders)`.
They are verification cases (known solution or self-convergence, a measured order of accuracy)
rather than physical benchmarks, hence the folder name. The meshes are built in the scripts
with `MeshBuilder2D`; all cases run on the CPU in well under a minute each (most of it
compilation) and write no output files.

Run one with, e.g., `julia --project=<env with XCALibre> heat_decay.jl`.

| Script | Solver | What it checks | Reference | Euler | CrankNicolson |
|---|---|---|---|---|---|
| `heat_decay.jl` | `HeatConduction` | Time operator on a scalar; also `BDF2` (order 2) | exact semi-discrete solution 1 + cos(πx)exp(λₕt) | 1.0 | 2.0 |
| `shear_wave_piso.jl` | `PISO` | PISO stage structure (predictor, correctors) | exact semi-discrete solution sin(2πy)exp(λₕνt) | 1.0 | 2.0 |
| `shear_wave_les.jl` | `PISO`, `Smagorinsky` | time level of the eddy viscosity | CN at Δt/16 | 1.0 | 2.0 |
| `oscillating_wall.jl` | `PISO` | time-dependent boundary values (`DirichletFunction`) | CN at Δt/16 | 1.0 | 2.0 |
| `taylor_green_advected.jl` | `PISO` | convecting flux and pressure coupling | CN at Δt/16 | 1.0 | 2.0 |
| `acoustic_wave_cpiso.jl` | `CPISO`, `Compressible`, `SensibleEnthalpy` | compressible time terms, `outer_loops` | CN at Δt/32 | see below | 2.0 |

Orders are those of the finest pairs of time steps. Notes:

- λₕ is the eigenvalue of the discrete Laplacian for the mode, so the errors of the first two cases
  are purely temporal. The other cases have no simple discrete solution and are measured against
  a run with a 16 (32) times smaller time step on the same mesh.
- `shear_wave_les.jl` uses Smagorinsky because WALE gives ν_t = 0 in pure shear. The case gives no
  initial `nut`, so the driver derives ν_t of the initial field at start-up; a given `nut` is kept
  on the first step, which costs CrankNicolson its order.
- `acoustic_wave_cpiso.jl`: CrankNicolson takes `outer_loops = 2` (each pass linearises the density
  about its start, and the passes converge); Euler runs with one pass. The one-pass Euler error
  stays near 1.8 Pa as Δt falls: a single pass converges to a solution that is off by an amount
  independent of Δt. With `outer_loops = 4` the Euler error falls to 0.08 Pa at Δt/8.

Variable time-step patterns need an internal post-processing hook to prescribe the steps;
`test/gate/time.jl` covers them.

`heat_decay.jl` is run by the test suite (`test/cases/test_transient_verification_examples.jl`);
the shear wave of `shear_wave_piso.jl` is tested in `test/gate/time.jl`.

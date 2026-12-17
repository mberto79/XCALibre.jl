# XCALibre.jl tests

## Layout
- `runtests.jl`: tier selector + explicit ordered file registry (`TIERS`), the single index of what runs
- `unit/<Module>/test_<topic>.jl`: tiny-mesh checks; folder = `src/` module under test
- `cases/test_<case>.jl`: short end-to-end simulations with physics assertions
- `distributed/`: release-tier MPI files (GPU ranks, 3 ranks, scaling, the full godunov set), not in a tier: `julia --project=<env with MPI, PETSc; CUDA for test_gpu*> test/distributed/runtests_mpi.jl [file...]` runs each at its rank counts
- `gate/`: fast gate, tier `gate`. One table-driven file per theme, written once and run on the CPU, CUDA and 2-rank MPI (`TB`, helpers in `common.jl`); off the CPU each row also matches the serial host result. `fingerprints.jl`: every algorithm and model for a few iterations, compared with references when `XCAL_FINGERPRINTS=<dir>` is set, and with `XCAL_FILES=<dir>` every file it writes (VTK, OpenFOAM, post-processing) byte for byte (`XCAL_FILES_MAKE=1` writes them); any change is reported with its relative size, and a round-off change is accepted by refreshing the references (`XCAL_FINGERPRINT_MAKE=1`). In one `gate.jl` run the cpu backend stores its serial results and the later backends compare against them. All backends: `julia --project=<env with CUDA, MPI, PETSc> test/gate/gate.jl [cpu cuda mpi] [-- themes]`; one backend: `test/gate/run.jl`
- `gpu/test_<topic>.jl`: CPU/GPU comparisons, not in a tier (need a GPU): `julia --project=<env with XCALibre and CUDA> test/gpu/test_<topic>.jl`
- `grids/`, `CBC_Data/`, `Fluids_NIST_Data/`: test data

## Naming
`test_<topic>.jl`; a file not listed in `TIERS` never runs.

## Running
- All tiers (default): `] test XCALibre`
- Select: `Pkg.test("XCALibre"; test_args=["unit"])` or `["cases", "gate"]`
- Env: `XCAL_TEST_TIER=unit,cases`; direct: `julia --project=test test/runtests.jl unit`
- Unknown tier names error with the valid list; per-file times and a sorted summary print at the end

## Adding a test
1. Create `unit/<Module>/test_<topic>.jl` (or `cases/test_<case>.jl`)
2. Add its path to the tier in `runtests.jl`
3. Load grids via `pkgdir(XCALibre, ...)`; `workgroupsize(mesh)` comes from `runtests.jl`

## Budget and conventions
- Three tiers by when they run. Developing: the rows you touched, on the CPU, in one long-lived Julia session (Revise), seconds. End of a piece of work: its theme files and the CPU fingerprints, minutes. Before a pull request: the whole gate on every backend (`gate.jl`; `--warm` sends the CPU run to a session listening on `dev/jl.sock`). `XCAL_CELLS=a,b` runs named rows of `fingerprints.jl` and `restart.jl`
- Gate budgets (warm CPU): a row about 1 s, a theme file 60 s, the CPU run 180 s; `gate.jl --warm` prints `OVER BUDGET`, fixed like a failure
- Each check has one home: the CPU proves the maths and exactness; CUDA and MPI rows show the device or distributed path matches the CPU (one row per kernel family); fingerprints catch result changes, so theme tests do not rerun cases for numbers. A new row names the property no existing row checks
- CI, no coverage, one parallel job per tier (unit, cases and gate on Julia 1.10 and the latest release). Job times, 1.10 / latest: unit ~13 / 15 min, cases ~10 / 13 min, gate (CPU and MPI; MPI on the latest release only); the slowest job sets the wall-clock. About 70% of test time is compilation, so cutting steps in a file rarely helps: cut distinct specialisations instead
- Most unit files take seconds; each case under ~15 s on a desktop CPU
- Unit: tiny meshes, assert the property (exactness, conservation, sign, types)
- Cases: assert physics (convergence, reference values), not just "it ran"

## Index (tier -> folder -> file)
unit/Solvers: test_compressible_mass_flux, test_consistent_coupling (SIMPLEC)
cases: test_2d_laplace_*, test_transient_verification_examples (runs examples/transient_verification/heat_decay.jl), test_adaptive_dt, test_*incompressible* (pitzdaily_LES: KEquation+Smagorinsky; transient_laminar_BFS: Euler+CrankNicolson), test_2d_taylor_couette_laminar, test_*compressible* (flatplate files hold viscosity/wall-BC variants), test_2d_godunov_supersonic_cylinder (+ _RANS), test_2d_multiphase_*, test_2d_EFM
gate: bcs (physical constraints, Neumann and Robin conditions, DirichletFunction face values and flux, boundary accumulation, periodic channel), gradients (LeastSquares exactness, boundary values, convergence, limiter bounds and Venkatakrishnan behaviour, float types, 0.7.2 forms), mesh (wall distance, bounding box and LES Empty distance, check_mesh, reordering, readers and OpenFOAM writer, face orientation, boundary distance, UNV2D geometry), fields_launch (broadcast, foreach_cell, launch!, initialise! from a function, setField regions, volume integrals; KernelView, capture check, allocations, launch settings, value types), operators (LinearUpwind/LUSTDC/LUSTLU sources and the viscous stress and work on every backend; Laplacian hand matrix, second-order scheme identities and boundedness, stress exactness, boundary-face gradients, periodic conservation, periodic pair face values and weights, Equation and Bindings), models (wall-function production and empty patches, bound! and ghosts, face compressibility, Sutherland viscosity, schedule independence, KOmegaLKE diffusivities and production, ∇ω scheme, viscous work, kinetic-energy flux and total temperature, film Δt independence, mixture slip, NIST equations of state, LES steady refusal and float types over every registered model), time (dt-mode contract of TimeStepControl, Crank-Nicolson and BDF2 order 2 for conduction, PISO and cpiso!, godunov! local time stepping, Clock, Runtime forms), linear_solvers (stopping rule, outer-residual parity, unconverged warnings and shadow-vector breakdowns over every solver, preconditioner and precision on every backend; smoothers; native AMG solves, settings, hierarchy and matrix-free oracles; path rules, DILU, XVector; PETSc GAMG/hypre mappings), algorithms (face-flux reconstruction, potential flow continuity and pref, periodic face flux, Δt-independent steady state (PISO, cpiso!; Euler, BDF2), graded-mesh stability, non-orthogonal flux balance), driver (step! by step equals run!, step! with dt, continuation, stops on every rank, run!(model, config) twice and re-initialised fields, restart on MPI, algorithm contract, log files, WRITE requests, schedules, divergence, compute_geometry!/update_geometry!/rebind!, SIGINT), io_postprocess (patch integrals by wall condition, wall shear stress, pressure force, area-weighted boundary average; FieldAverage, FieldRMS, ReynoldsStress, Qcriterion and Probe exact against recorded samples in one run, window conversion over every accumulator; the fields each model writes; OpenFOAM writer, FOAMCase read-back, migration and VTK refusal on MPI), distributed (partition invariants and partition files on the CPU; on MPI halo exchange, reductions, adjoint and communicators, offline/reader/keyed decompositions, unsupported combinations, migration, rank-invariant SIMPLE with ghosts, exchange rounds, allocations and inference, Float32 mesh, failures on some ranks), conventions (coding rules on src/ with a budget per rule that may only go down, `@index` bound alone included; in-memory meshes; test_scheme on every built-in scheme and on broken schemes; runs docs/templates/*.jl), fingerprints
distributed (release tier): test_godunov_full (2, 3 ranks), test_gpu and test_gpu_godunov (2 GPU ranks), test_halo_subcomm (3 ranks: halos on a sub-communicator smaller than the world), test_scaling (1 2 4 8 ranks, spawns itself); helpers psimple_case, laplace_case, godunov_case

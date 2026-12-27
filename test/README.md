# XCALibre.jl tests

## Layout
- `runtests.jl`: tier selector + explicit ordered file registry (`TIERS`), the single index of what runs
- `unit/<Module>/test_<topic>.jl`: tiny-mesh checks; folder = `src/` module under test
- `cases/test_<case>.jl`: short end-to-end simulations with physics assertions
- `distributed/`: release-tier MPI files (GPU ranks, 3 ranks, scaling, the full godunov set), not in a tier: `julia --project=<env with MPI, PETSc; CUDA for test_gpu*> test/distributed/runtests_mpi.jl [file...]` runs each at its rank counts
- `gate/`: fast gate, tier `gate`. One table-driven file per theme, written once and run on the CPU, CUDA and 2-rank MPI (`TB`, helpers in `common.jl`); off the CPU each row also matches the serial host result. `fingerprints.jl`: every algorithm and model for a few iterations, compared with references when `XCAL_FINGERPRINTS=<dir>` is set, and with `XCAL_FILES=<dir>` every file it writes (VTK, OpenFOAM, post-processing) byte for byte (`XCAL_FILES_MAKE=1` writes them); any change is reported with its relative size, and a round-off change is accepted by refreshing the references (`XCAL_FINGERPRINT_MAKE=1`). `gate.jl` runs each file on each backend in a process of its own, as many at a time as fit in memory (most of the time is compilation, on one core per process); the CPU run of a file stores its serial results, and its other backends wait for them and compare. It ends within 30 min. Off the CPU a test keeps one row per kernel family (`on_device`); the CPU runs every row. All backends: `julia --project=<env with CUDA, MPI, PETSc> test/gate/gate.jl [cpu cuda mpi] [-- themes]`; one backend: `test/gate/run.jl`
- `gpu/test_<topic>.jl`: CPU/GPU comparisons, not in a tier (need a GPU): `julia --project=<env with XCALibre and CUDA> test/gpu/test_<topic>.jl`
- `grids/`, `CBC_Data/`, `Fluids_NIST_Data/`: test data

- `examples.jl`: tier `examples`, every script of `examples/` for one iteration on the CPU, so an API change that leaves one behind fails; `XCAL_EXAMPLES=part,of,names` selects some

## Naming
`test_<topic>.jl`; a file not listed in `TIERS` never runs.

## Running
- All tiers (default): `] test XCALibre`
- Select: `Pkg.test("XCALibre"; test_args=["unit"])` or `["cases", "examples", "gate"]`
- Env: `XCAL_TEST_TIER=unit,cases`; direct: `julia --project=test test/runtests.jl unit`
- Unknown tier names error with the valid list; per-file times and a sorted summary print at the end

## Adding a test
1. Create `unit/<Module>/test_<topic>.jl` (or `cases/test_<case>.jl`)
2. Add its path to the tier in `runtests.jl`
3. Load grids via `pkgdir(XCALibre, ...)`; `workgroupsize(mesh)` comes from `runtests.jl`

## Budget and conventions
- Three tiers by when they run. Developing: the rows you touched, on the CPU, in one long-lived Julia session (Revise), seconds. End of a piece of work: its theme files and the CPU fingerprints, minutes. Before a pull request: the whole gate on every backend (`gate.jl`). `XCAL_CELLS=a,b` runs named rows of `fingerprints.jl` and `restart.jl`
- Gate budgets (warm CPU): a row about 1 s, a theme file 60 s. `gate.jl` prints `OVER BUDGET` for a file over 180 s in its own process and for a run over 30 min, fixed like a failure. A new theme file goes into `gate/themes.jl`, longest first
- Each check has one home: the CPU proves the maths and exactness; CUDA and MPI rows show the device or distributed path matches the CPU (one row per kernel family); fingerprints catch result changes, so theme tests do not rerun cases for numbers. A new row names the property no existing row checks
- CI, no coverage, on Julia 1.10 and the latest release: parallel jobs for unit, cases, examples (latest release only) and each third of the gate (`XCAL_GATE_PART=1/3`; CPU, and MPI on the latest release only), 60 min at most each; the slowest job sets the wall-clock. About 70% of test time is compilation, so cutting steps in a file rarely helps: cut distinct specialisations instead
- Most unit files take seconds; each case under ~15 s on a desktop CPU
- Unit: tiny meshes, assert the property (exactness, conservation, sign, types)
- Cases: assert physics (convergence, reference values), not just "it ran"

## Index (tier -> folder -> file)
unit/Solvers: test_compressible_mass_flux, test_consistent_coupling (SIMPLEC)
cases: test_2d_laplace_*, test_transient_verification_examples (runs examples/transient_verification/heat_decay.jl), test_adaptive_dt, test_*incompressible* (pitzdaily_LES: KEquation+Smagorinsky; transient_laminar_BFS: Euler+CrankNicolson), test_2d_taylor_couette_laminar, test_*compressible* (flatplate files hold viscosity/wall-BC variants), test_2d_godunov_supersonic_cylinder (+ _RANS), test_2d_multiphase_*, test_2d_EFM
gate: one file per theme (`gate/themes.jl`); the first lines of each say what it checks
distributed (release tier): test_godunov_full (2, 3 ranks), test_gpu and test_gpu_godunov (2 GPU ranks), test_halo_subcomm (3 ranks: halos on a sub-communicator smaller than the world), test_scaling (1 2 4 8 ranks, spawns itself); helpers psimple_case, laplace_case, godunov_case

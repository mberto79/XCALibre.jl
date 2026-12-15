# XCALibre.jl tests

## Layout
- `runtests.jl`: tier selector + explicit ordered file registry (`TIERS`), the single index of what runs
- `unit/<Module>/test_<topic>.jl`: tiny-mesh checks; folder = `src/` module under test
- `cases/test_<case>.jl`: short end-to-end simulations with physics assertions
- `distributed/`: MPI tier, entry point `gate.jl`
- `gate/`: fast gate, tier `gate`. One table-driven file per theme, written once and run on the CPU, CUDA and 2-rank MPI (`TB`, helpers in `common.jl`); off the CPU each row also matches the serial host result. `fingerprints.jl`: every algorithm and model for a few iterations, compared with references when `XCAL_FINGERPRINTS=<dir>` is set; any change is reported with its relative size, and a round-off change is accepted by refreshing the references (`XCAL_FINGERPRINT_MAKE=1`). In one `gate.jl` run the cpu backend stores its serial results and the later backends compare against them. All backends: `julia --project=<env with CUDA, MPI, PETSc> test/gate/gate.jl [cpu cuda mpi] [-- themes]`; one backend: `test/gate/run.jl`
- `gpu/test_<topic>.jl`: CPU/GPU comparisons, not in a tier (need a GPU): `julia --project=<env with XCALibre and CUDA> test/gpu/test_<topic>.jl`
- `grids/`, `CBC_Data/`, `Fluids_NIST_Data/`: test data

## Naming
`test_<topic>.jl`; a file not listed in `TIERS` never runs.

## Running
- All tiers (default): `] test XCALibre`
- Select: `Pkg.test("XCALibre"; test_args=["unit"])` or `["cases", "distributed"]`
- Env: `XCAL_TEST_TIER=unit,cases`; direct: `julia --project=test test/runtests.jl unit`
- Unknown tier names error with the valid list; per-file times and a sorted summary print at the end

## Adding a test
1. Create `unit/<Module>/test_<topic>.jl` (or `cases/test_<case>.jl`)
2. Add its path to the tier in `runtests.jl`
3. Load grids via `pkgdir(XCALibre, ...)`; `workgroupsize(mesh)` comes from `runtests.jl`

## Budget and conventions
- CI, no coverage, one parallel job per tier (unit and cases on Julia 1.10 and the latest release, distributed on the latest release only). Job times, 1.10 / latest: unit ~13 / 15 min, cases ~10 / 13 min, distributed ~11 min, gate (CPU and MPI; MPI on the latest release only); the slowest job sets the wall-clock. About 70% of test time is compilation, so cutting steps in a file rarely helps: cut distinct specialisations instead
- Most unit files take seconds; each case under ~15 s on a desktop CPU
- Unit: tiny meshes, assert the property (exactness, conservation, sign, types)
- Cases: assert physics (convergence, reference values), not just "it ran"

## Index (tier -> folder -> file)
unit/IOFormats: test_foam_writer_unset_bcs
unit/Multithread: test_kernel_index_pattern (source scan: `@index` bound on its own)
unit: test_conventions (coding rules on src/ with a budget per rule that may only go down; the check is `XCALibre.Testing.check_conventions`), test_testing (in-memory meshes, test_scheme on every built-in scheme and on broken schemes), test_templates (runs docs/templates/*.jl)
unit/Solvers: test_compressible_mass_flux, test_consistent_coupling (SIMPLEC), test_film_dt_consistency
unit/ModelPhysics: test_wall_function_* and test_wall_production_density (wall functions), test_viscosity_models, test_parallel_cell_updates, test_lke_diffusion, test_lke_production, test_omega_gradient_scheme, test_les_steady_error, test_viscous_work, test_kinetic_energy_flux, test_thermo_psi_time, test_fluidProperties (NIST), test_turbulence_float_types
unit/Postprocess: test_boundary_average (area weighting), test_field_average, test_field_rms, test_reynolds_stress, test_qcriterion_window, test_post_process_transient, test_post_process_steady, test_viscous_force_bcs, test_probe
cases: test_2d_laplace_*, test_transient_verification_examples (runs examples/transient_verification/heat_decay.jl), test_adaptive_dt, test_*incompressible* (pitzdaily_LES: KEquation+Smagorinsky; transient_laminar_BFS: Euler+CrankNicolson), test_2d_taylor_couette_laminar, test_*compressible* (flatplate files hold viscosity/wall-BC variants), test_2d_godunov_supersonic_cylinder (+ _RANS), test_2d_multiphase_*, test_2d_EFM
gate: bcs (physical constraints, Neumann and Robin conditions, DirichletFunction face values and flux, boundary accumulation, periodic channel), gradients (LeastSquares exactness, boundary values, convergence, limiter bounds and Venkatakrishnan behaviour, float types, 0.7.2 forms), mesh (wall distance, bounding box and LES Empty distance, check_mesh, reordering, readers and OpenFOAM writer, face orientation, boundary distance, UNV2D geometry), fields_launch (broadcast, foreach_cell, launch!, initialise! from a function, setField regions, volume integrals; KernelView, capture check, allocations, launch settings, value types), operators (LinearUpwind/LUSTDC/LUSTLU sources and the viscous stress and work on every backend; Laplacian hand matrix, second-order scheme identities and boundedness, stress exactness, boundary-face gradients, periodic conservation, Equation and Bindings), time (dt-mode contract of TimeStepControl, Crank-Nicolson order 2 for conduction, PISO and cpiso!, godunov! local time stepping, Clock, Runtime forms), linear_solvers (stopping rule, outer-residual parity, unconverged warnings and shadow-vector breakdowns over every solver, preconditioner and precision on every backend; smoothers; native AMG solves, settings, hierarchy and matrix-free oracles; path rules, DILU, XVector; PETSc GAMG/hypre mappings), algorithms (face-flux reconstruction, potential flow continuity and pref, periodic face flux, Δt-independent steady state, graded-mesh stability, non-orthogonal flux balance), driver (step! by step equals run!, step! with dt, continuation, stops on every rank, run!(model, config) twice and re-initialised fields, restart on MPI, algorithm contract, log files, divergence, compute_geometry!/update_geometry!/rebind!, SIGINT), fingerprints
distributed: gate.jl (MPI gate: one 2-rank gate_session.jl including each file in its own module; test_halo, test_halo_subcomm and test_turbulence_sst_wallfn at 3 ranks, skipped unless `XCALIBRE_TEST_MAX_RANKS` >= 3, which CI sets). Other files and rank counts: `runtests_mpi.jl`

## Not registered (known issues)
- unit/ModelPhysics/test_mixture_multiphase.jl: needs `examples/0_GRIDS/unit_test_stage2.unv` (missing)

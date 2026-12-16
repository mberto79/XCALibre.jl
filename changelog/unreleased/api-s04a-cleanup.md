* fixed: `RotatingFrames2D` and `RotatingFrames3D` run on GPU; on CPU the MRF face flux and the polar velocity change by round-off (about 1e-17 and 2e-16).
* changed: The first run of a distributed case compiles about 5x faster (`DistributedMesh` is held by reference in every field); results are unchanged.
* fixed: A second `run!(sim)` of a compressible or density-based case continues bit for bit. After `rebind!` or `update_geometry!` the next run starts afresh from the fields, its flux included.
* fixed: `boundary_average` runs on a GPU mesh; before, it failed with a scalar-indexing error.
* changed: `launch!`, `foreach_cell` and `foreach_face` synchronise after each kernel and run on the backend their arguments share; arguments on different backends raise an `ArgumentError`.
* changed: `exchange!(field)` replaces `sync!(field, mesh, config)`. `check_ghosts(field)`, `halo_exchange!(field, halo)` and the distributed field and halo constructors take the backend from the field or mesh.
* fixed: On a distributed mesh `NutMixingLengthWallFunction` exchanges the wall-cell `nut` it sets; before, ghost cells kept the value without the wall function.
* removed: `xcal_foreach(f, arr, config)` and the `config` forms of `interpolate!`, `update_nueff!`, `flux!`, `inverse_diagonal!`, `H!` and `correct_velocity!`; use `foreach_cell(f, field)` and the forms without `config`.
* changed: `scheme!` methods take `face_gDiff` after `faces`, and `boundary_interpolation!` methods take `faces, cells` before `boundary_cellsID`.
* changed: `run!(model, config)` and `Simulation(model, config)` read restart files and set up output with the launch settings of `config.hardware`.
* changed: Partition files (`.xdm`) are format 2; format 1 files are refused at load with a message to regenerate them with `partition_mesh`.
* removed: `eltype` on fields and the internal `_get_float(mesh)`; `value_type` is the one spelling of the float type of a mesh or field.
* changed: `Grad` has no `limited` keyword: `Grad(φ; limiter, raw=∇φ)` limits a copy of the raw gradient `∇φ`. `bcs=Prefilled()` replaces `bcs=nothing` for a face buffer the caller fills.
* changed: A convection scheme that needs a cell gradient (`LinearUpwind()`, `LUSTLU()`, `Limited(s)`) and has none is an `ArgumentError` at bind; before, it warned and dropped to first order.
* fixed: `solve!` and `assemble!` compute the convection gradient an `Equation` binds with boundary values at the run time; before, time-dependent boundary values entered the face correction at t = 0.
* removed: `is_second_order(scheme)` (use `!isempty(requires(scheme))`), the zero-argument `Divergence{S}()` (use `Divergence(S())`) and the generic `Limited{S}()` and `Bounded{S}()` constructors.
* changed: `XCALibre.Testing.check_conventions(path; exclude=())` skips the files named in `exclude`; it no longer exempts two files by path itself.
* changed: `he` takes any convection scheme; the kinetic-energy face value is that of h + K less that of h, with jointly limited gradients. Results change with `LimitedLinearUpwind()`, otherwise by round-off.
* changed: `turbulence!` has no `prev` argument. `H!`, `inverse_diagonal!`, `TimeFlux`, `LaggedTerms`, `correct_mass_flux!` and turbulence and `he` `initialise` take the bound `Equation`, whose terms are found by kind.
* changed: `Equation(...; relaxation=nothing)` relaxes neither matrix nor solution, and `Schemes(time=CrankNicolson)` stores `CrankNicolson()`.
* removed: `Src` (use `Source`), `solve_equation!`, `remove_pressure_source!`, `boundary_reference`, `nonorthogonal_solves`, `unwrap_eqn` and `get_source_sign`.
* changed: `SolveStats` reports the iterations and convergence each linear solve measured, per component and on every solver path, and every non-orthogonal pressure pass is logged.
* removed: `final_residual` of `SolveStats` and of the log series (`sim.log.p.final_residual`); it was never measured, and convergence is tested on the initial residual.
* changed: `linsolve!(eqn)` returns `SolveStats`, and `solve!(eqn, source)` is for vector unknowns.
* changed: Algorithms declare time-scheme and distributed support as traits (`supports`, `distributed_ready`), checked when the simulation is built; `check_distributed_support`, `reject_crank_nicolson` and `check_time_schemes` are removed.
* changed: A steady run refuses every time scheme but `SteadyState` with an `ArgumentError` when the simulation is built; before, `Euler` was silently ignored.
* fixed: SIMPLE, CSIMPLE, multiphase and `godunov!` runs set the face ν_t from the initial cells at the start; before, their first steps could read a zero or stale face ν_t.
* fixed: `godunov!` starts its diffusive time-step limit from ν + ν_t of the initial cells, not ν alone.
* changed: The final-corrector relaxation is an `Equation` setting, `final_relax` (default 1), taken by `relax!(eqn; final=true)`; the `factor` keyword of `relax!` is removed.
* fixed: The multiphase solver and the film model use one face value of rD = V/a_P on each periodic pair; before, each face of a pair took its own cell's value.
* changed: The film momentum pressure force h∇P_L/ρ is an extra source of `solve!`, removed from H as assembled, instead of a hand-written removal (round-off change).
* fixed: A pressure reference `pref` adds diagonal × `pref` to the right-hand side of cell 1 instead of replacing it; CSIMPLE and CPISO apply it whatever `ncorrectors`.
* changed: Momentum face fields have their own buffers, and `momentum.Uf` holds the face velocity of the corrected U at the end of every step, so restarted runs match straight ones.
* fixed: The k wall function reads the wall velocity from the face values of ∇U; before, it read `momentum.Uf` as last written (zero in multiphase runs).
* removed: The unused face-velocity argument of `StrainRate(gradU, gradUT, U)`.
* fixed: A `Corrected()` Laplacian adds the explicit non-orthogonal correction to the pressure equation in every solve, also with `ncorrectors = 0`; `Orthogonal()` adds none.
* changed: Transient PISO and CPISO cases with pressure `relax < 1` on non-orthogonal meshes may need `relax = 1` or `ncorrectors ≥ 1` with the corrected pressure Laplacian.
* changed: `godunov!` limits the MUSCL reconstruction gradients of p and ρ with the `limiter` of `p`; before, they were never limited.
* fixed: The enthalpy viscous work at a periodic pair uses the Laplacian coefficient of the parent face on both faces, so the pair is conservative on skewed cells.
* fixed: Multiphase face terms that difference two cells, the interface normal and the face curvature take the cell across a periodic seam; before, gravity and surface tension vanished there.
* fixed: VOF and mixture alpha transport treats a periodic pair as an interior face (upwind, van Leer, compression, MULES, mixture drift), keeping alpha within [0, 1] across the seam.
* fixed: The interface and film Courant numbers and the MULES predictor include the flux through boundary faces; before, they skipped open patches and periodic pairs.
* added: `check_conventions` rule `periodic`: solver and model code reaches periodic face pairs through `connection_loop!`, `face_term!` and the connected interpolations, not by naming periodic types.
* changed: Linear face values and coefficients on a periodic pair share the interior-face weight; rD, ∇α and drift used the face-distance weight, equal on planar seams, so results change by round-off.
* added: `interpolate!(φf, φ, scheme, flux, bcs[, time]; grad)` gives face values of any convection scheme, periodic pairs included.
* deprecated: `interpolate_upwind!(φf, φ, ṁf, config)` and `interpolate_vanleer!(φf, φ, ∇φ, ṁf, config)`; use `interpolate!(φf, φ, Upwind(), ṁf, ())` and `interpolate!(φf, φ, TVD(VanLeer()), ṁf, (); grad=∇φ)`.
* added: Convection scheme `TVD(limiter)`, ``\phi_f = \phi_U + \psi(r)(\phi_D - \phi_U)/2`` with the ratio of `Limited`; the limiters `VanLeer`, `MinMod`, `Superbee` (exported as before, now subtypes of the new `FluxLimiter`) serve `TVD` and `MUSCL`.
* fixed: VOF and mixture alpha and drift face values use `TVD(VanLeer())`; the old van Leer ratio lacked the −1 (first order), so their results change.
* fixed: Interface and film Courant numbers are ½Σ|F_f|/V, equal to |U|/Δx for uniform flow as the convective one; they were twice that, so adaptive steps they limit double.
* fixed: The kinetic-energy gradient of the second-order h + K energy equation crosses periodic seams as h does; it was zero-gradient there, so ∇(h + K) broke at the seam.
* changed: `ncorrectors > 0` raises an `ArgumentError` for algorithms without non-orthogonal correctors (multiphase, film, Godunov, conduction) instead of being ignored.
* changed: A multiphase case whose periodic shift is not perpendicular to gravity is refused at set-up; both faces of a pair take one g·h, exact only for g ⊥ shift.
* fixed: The mixture drift flux −U_r·S α(1−α) takes α upwind by the drift flux's own sign, as in OpenFOAM's driftFlux, not by the mass flux; mixture results change slightly.
* changed: `grad!` of a limited gradient bound over a raw one copies the raw gradient and limits it without computing it; the caller refreshes the raw one first, so SST computes ∇k and ∇ω once per iteration.
* changed: The solver refreshes the bound ∇U right after the velocity correction, so `momentum.Uf` is the face velocity of the corrected U whatever the turbulence model; turbulence models read ∇U instead of computing it.
* fixed: A mesh read back from a `.xdm` file, and each part of a decomposed mesh, has the Laplacian face coefficients of the serial mesh bit for bit under any Julia flags (`--check-bounds=yes` included); results may change by round-off.
* changed: On a 2D mesh a vector unknown is solved and reported for x and y only: `solve!` of a vector returns two `SolveStats`, `sim.log` has no `Uz` series, and the progress line and `residuals.csv` have no `Uz` column. `run!(model, config)` still returns a zero `Uz`.

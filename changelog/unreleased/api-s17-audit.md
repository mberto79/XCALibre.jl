* fixed: turbulence models are carried by the mass flux and density of the flow; with a density other than one, `k` and `ω` were convected by the volume flux.
* fixed: gradient limiters and `bound!` read the neighbours across periodic patches; `MFaceBased` limits each component of a vector.
* fixed: the slip velocity of `DriftFlux` includes `∂U/∂t`; the film restarts with the wetting of its fields.
* fixed: `relax` of the pressure holds in every outer pass but the last of `PISO` and `CPISO`.
* fixed: `CPISO` no longer holds the density above 0.001 kg/m³; a pressure corrector keeps the pressure positive instead.
* fixed: a rejected time step restores the state of the models; `update_geometry!` starts the time scheme afresh.
* fixed: adaptive steps land on `end_time`; boundary data of explicit `Godunov` runs are those of the new time.
* added: `transport(region, φ)`, the rate and convection of a quantity per unit mass by the flow of a region, and `carrier(region)`, its density and flux.
* changed: time integration is one module, `XCALibre.TimeIntegration`, which finds what a time scheme predicts and keeps from the terms of the equations.
* changed: `add_flux!(F, eqn)` gives the conservative face flux of any solved equation; pressure–velocity algorithms compose one `Elimination` of the momentum equation.
* changed: models that read the corrected flow update at `AfterCorrection()`, previously `AfterMomentum()`: the energy equation is solved after the pressure, with a conservative flux.
* fixed: `CSIMPLE` and `CPISO` relax the density with its own factor only, no longer with that of the pressure.
* fixed: `CPISO` with one outer pass no longer amplifies sound with `InternalEnergy`: its pressure equation takes the isentropic compressibility for both forms of the energy.
* fixed: `MomentumFlux` weighs its flux with the density of the flow.
* changed: a monitor is parameters alone, on the contract of a model; `every`, `start`, `stop`, `name` and `format` are keywords of every monitor.
* removed: the `monitor` keyword of `Adaptive`: Courant numbers are computed under a time-step mode or when a `Courant` monitor asks for them.
* added: `FluxCorrected(bounds)`, the bounds of an explicit transport kept by limiting its fluxes, and the term `FaceFlux(F, φ)`; `VOFPISO` solves `alpha` as such an equation and logs its residual.
* added: bounded transport of any explicit equation: `bounds=FluxCorrected(...)`.
* changed: matrix relaxation is `MatrixRelaxation()` and field relaxation `FieldRelaxation()`; `Implicit(term)` and `Explicit(term)` mark terms only.
* changed: `Equation` takes one `bounds` keyword in place of `bounds` and `limit`.
* added: `kept!(∇φ)`: a gradient is computed by its readers with `refresh!`, unless its owner declares that it keeps it current.
* added: sources of the conserved quantities of a density-based flow, `sources = (rhoU = ..., rhoE = ...)`.
* fixed: surface tension of a film on non-orthogonal faces takes the same normal gradient as the thickness equation.
* fixed: an eddy viscosity set in wall cells is set before the face values are interpolated from them.
* fixed: `HelmholtzEnergy` gives the specific heat `cp`, the expansion coefficient and the entropy correctly, in SI units.
* added: `TwoPhaseMixture(N2(); p)`, the liquid and vapour of a real fluid at saturation.
* removed: `StrainRate`, `Vorticity`, `Dev`, `Dev2`, `Sqr` and `MagSqr`; write `symm(∇U[i])`, `skew`, `dev`, `dev2` and `magsqr` where they are read.
* breaking: the `time` of a `Simulation` says how a case advances, `Steady(iterations=n)` or `Transient(scheme; dt, end_time)`, in place of `Runtime`, `Physics(time=...)` and `Configuration(time=...)`.
* breaking: `Steady(stop_when=Converged(1e-7; p=1e-5))` gives the residuals that end a run, previously `SolverSetup(convergence=...)`; `Settled(monitor, column; ...)` ends it when a monitored value settles.
* breaking: conditions, schemes, solver and residuals of an energy equation are given under `T`, with every energy model; `Dirichlet` replaces `FixedTemperature`.
* breaking: `Godunov` takes its time scheme from `Transient(RK2(); dt)`; a steady run marches in the pseudo-time of `Godunov(pseudo_time=LocalTimeStepping(...))`.
* breaking: `SolverSetup(limit=...)` becomes `p_limits` of `CSIMPLE`, `CSIMPLEC` and `CPISO`; `max_alpha_courant` of `Adaptive` becomes `VOFPISO(max_interface_courant=...)`.
* breaking: `TwoPhaseMixture(; tracked=:water, ...)` names the phase whose fraction is `alpha`.
* added: `default` entries of `schemes` and `solvers` for every field without its own; an entry nothing reads is an error, an unused `divergence` a warning.
* added: `SolverSetup()` without a `solver` takes `Cg()` for a symmetric equation and `Bicgstab()` otherwise.
* changed: an elliptic equation, as the pressure of an incompressible flow, takes `AMG()` when no `preconditioner` is given: four times faster on 45 000 cells.
* fixed: implicit `Godunov` steps take the source of every momentum component in their matrix; a `Bounded` scheme no longer changes the mass flux of `VOFPISO` at a boundary.
* added: every condition of a scalar for the temperature of compressible flows, `Neumann`, `NeumannFunction`, `DirichletFunction`, `InletOutlet` and `Robin` included.
* fixed: convection schemes with a gradient or a limiter keep their order across periodic patches, where they fell back to upwind.
* changed: the solves of one time step of a diffusion equation, such as the pressure of `PISO`, share a preconditioner: up to twice as fast on a GPU with `AMG()`.
* changed: the face flux of a solved equation costs a fourteenth of its former time on a GPU: a `PISO` step on 125 000 cells takes a third less.
* fixed: `outer_loops` of a film case repeats the pass within a time step until height and velocity agree; it was limited to one.
* fixed: a boundary condition can read the named values and patch data of a model of its region.
* fixed: averages and other post-processed fields are written with zero-gradient patches in OpenFOAM format, no longer with the conditions of the field they come from.
* breaking: `using XCALibre` exports the names of a case and of the extension points only; internal ones are read with `using XCALibre.Mesh: ...`. The operator `→` is `ModelEquation(model, eqn)`.
* fixed: `AMG` on a singular matrix, the pressure of a closed domain with no `pref`, no longer lets the mean of the solution grow until the run fails.
* changed: the logged residual of `Godunov` is the change over one step relative to the quantity, as in every algorithm; it grows with the Courant number of a steady run.

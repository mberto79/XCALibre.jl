* fixed: turbulence models are carried by the mass flux of the flow and its density: `k` and `ω` of a flow with a density other than one were convected by the volume flux.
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
* removed: `MULES` and `mules!`; an equation takes `bounds=FluxCorrected(...)`.
* changed: matrix relaxation is `MatrixRelaxation()` and field relaxation `FieldRelaxation()`; `Implicit(term)` and `Explicit(term)` mark terms only.
* changed: `Equation` takes one `bounds` keyword in place of `bounds` and `limit`.
* added: `kept!(∇φ)`: a gradient is computed by its readers with `refresh!`, unless its owner declares that it keeps it current.
* added: sources of the conserved quantities of a density-based flow, `sources = (rhoU = ..., rhoE = ...)`.
* fixed: surface tension of a film on non-orthogonal faces takes the same normal gradient as the thickness equation.
* fixed: an eddy viscosity set in wall cells is set before the face values are interpolated from them.
* fixed: `HelmholtzEnergy` gives the specific heat `cp`, the expansion coefficient and the entropy correctly, in SI units.
* added: `TwoPhaseMixture(N2(); p)`, the liquid and vapour of a real fluid at saturation.
* removed: `StrainRate`, `Vorticity`, `Dev`, `Dev2`, `Sqr` and `MagSqr`; write `symm(∇U[i])`, `skew`, `dev`, `dev2` and `magsqr` where they are read.

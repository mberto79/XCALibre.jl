* fixed: `Source` of a constant vector read past its end; a number or a 3-vector is now a uniform value.
* added: The coefficients of `Time`, `Laplacian` and `Si`, `Source` and the case `sources` take a number or a 3-vector: `Laplacian(0.1, φ)`, `sources=(U=(0.1, 0, 0),)`.
* changed: Heat in a turbulent flow diffuses with `ν/Pr + ν_t/Pr_t`; it was `(ν + ν_t)/Pr`. The energy models take `Pr_t` (default 0.85).
* added: Walls with a wall function on `nut` take the thermal log law, for every energy model.
* added: `TotalPressure`, `TotalTemperature`, `FlowDirection` and `MassFlowInlet`, conditions of an inlet from a reservoir or of a given mass flow.
* added: `Incompressible()` takes `energy=SensibleEnthalpy(Tref=...)` with `Newtonian(...; cp, kappa)`, and joins solids by `ConjugateHeat`.
* fixed: `SIMPLEC` and `CSIMPLEC` left the non-orthogonal part of the pressure gradient out of their consistency term: on distorted meshes they now converge to the solution of `SIMPLE`.
* added: `Godunov` flows exchange heat with `ConjugateHeat`, `ExternalWall` and `FixedHeatFlux`; its time step also bounds the diffusion of heat.
* breaking: The conductivity fields of a material are `kappa` and `kappaf` (were `k`, `kf`), so that heat and turbulence models share a region.
* added: `newton!(system)`, Newton's method for equations of your own, nonlinear and coupled in any way; `FieldSplit()` solves scalars and vectors of a `System` with a solver each.
* added: Coefficients that are functions of the unknown, `Laplacian(φ -> 1 + φ^2, φ)`, `Time(θ, h)` and `map(f, a, b)`; tensor unknowns; `ElasticStress` and `Traction` for elastic solids.
* added: `adjoint_gradient` of a steady flow with its turbulence, wall functions and heat, for results given as `CellSum` or `PatchSum`.
* added: `gravity` of `Incompressible` (buoyancy by `Newtonian(beta=...)`), `WeaklyCompressible` and `Compressible`, balanced with the pressure so that a fluid at rest stays at rest on any mesh.
* breaking: `RotatingWall` and `Cylindrical` take `origin=`, as `Periodic` and `RotatingZone` do (was `centre=`).
* changed: `generate!(builder)` returns a mesh ready to use, and all shapes take `inside=`.
* changed: Loops share the threads of the solver, short ones run on one, and gradients and face values already known are not computed again.
* fixed: `Bicgstab()` with `ILU0GPU` and `Cg()` with `IC0GPU` on AMD devices.
* fixed: Two faces between the same two cells, as in some polyhedral meshes, both count in the matrix; one of them was lost.
* added: A thin film as a region under a gas (`FilmSurface()`), on the `surface_mesh` of patches of a 3D mesh, flat or curved, with moving walls; the gas is laminar, RANS or LES.
* added: `FilmTurbulence()` and `FilmEnergy()` for thin films, which exchange heat with solids (`ConjugateHeat`) and gases.
* added: `split_patch` cuts a patch in two, for a drain or a heated part.
* added: `Godunov` flows take `Sutherland`, `Polynomial` and `Tabulated` properties and `gravity`, balanced in a gas at rest.
* breaking: The flux of a `StateField` equation is a `StateFlux` with `state_flux` methods; `Divergence(F, W; scheme)` takes its reconstruction.
* added: `Sc_t` and `alpha_min` of `DriftFlux`, constants until now.
* breaking: `KOmegaSST` takes the constants `gamma1` and `gamma2` in place of `kappa`, from which it computed them.
* added: `face(φ, scheme; flux, grad)` and `FaceView(φ, scheme; ...)` hold the scheme of their face values, so that `interpolate!(φf)` needs nothing else; `Harmonic()` and `Weighted(w)` interpolation.
* breaking: `VOFPISO` solves `VOF` flows only; `DriftFluxPISO()` is the algorithm of `DriftFlux` flows and the default there.
* fixed: The adaptive time step of a `DriftFlux` flow follows its faster phase and the turbulent dispersion; it read the mixture alone, and an interface limit.
* fixed: The momentum of a `DriftFlux` flow is carried by the mass flux of its two phases, and the stress of the drift has the factor `ρ₁ρ₂/ρ`; its results change.
* changed: The slip of `DriftFlux` follows the response time of the grains, so that it converges with the time step also for heavy ones.
* changed: A `DriftFlux` flow refuses a `sigma` that is not zero, which had no effect; `TwoPhaseMixture(N2(); p, sigma=0.0)` gives a real fluid without it.
* added: `@field formula`, a field given by a formula of others: a coefficient, a flux, an integrand, or by names (`@field(:p + :rho*(:U⋅:U)/2)`) what a monitor or a query takes.
* added: Monitors `SurfaceIntegral`, `VolumeIntegral` and `HeatFlow`; averages, integrals, extremes and running means take a formula of names, and volume ones a cell `group`.
* fixed: Cells next to a fixed `p_rgh` took half of its gradient into their velocity in `VOF` and `DriftFlux` flows.
* fixed: `Forces` takes the pressure and the viscosity at the faces, as the momentum equation does, in place of those of the cells.
* fixed: `MassFlux()` weights of `VOF`, `DriftFlux` and film flows are mass fluxes.
* fixed: The face density of `CPISO` follows the pressure of its corrector, so that one pass is more accurate for sound waves; results change slightly.
* added: Sources given by formulas, `sources = (T = @field(...), U = LinearSource(0, @field(-:nu/K); group=:plug))`, without a type of one's own.
* added: Formulas name the geometry (`:centre`, `:normal`, `:area`, `:volume`) and the wall stress, `ViscousTraction(:U)`.
* fixed: Broadcasts of fields take their constants in the precision of the result, so `Float32` runs on a GPU compute no `Float64`.

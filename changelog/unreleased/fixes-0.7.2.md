* fixed: `KOmega`, `KOmegaSST`, `KEquation` and `KOmegaLKE` convect with the mass flux of their density-weighted equations; results change where the density is not 1, and in compressible `KOmegaLKE` runs.
* fixed: Conduction in solids assembles ∇·(k∇T); it used 1/k, so transient runs, non-uniform conductivities and imposed fluxes gave wrong temperatures.
* fixed: `cpiso!` with `Euler` and `outer_loops` above 1 advanced the solution once per pass; each pass now starts from the values at the start of the step.
* fixed: The surface tension of `VOF` had opposite signs in the momentum predictor and in the pressure equation.
* fixed: The slip velocity of `Mixture` takes the unsteady acceleration ∂U/∂t of the last step; it was always zero.
* fixed: van Leer face values are second order for smooth profiles; the slope ratio lacked its -1. `VOF` and `Mixture` results change slightly.
* fixed: `MFaceBased()` limits each component of a vector by its own values; velocities were compared as whole vectors, so second-order convection with it changes.
* fixed: `HelmholtzEnergy` gives the specific heat `cp` and the expansion coefficient correctly, and no longer exchanges the latter with the entropy.
* fixed: `AMG` on a singular matrix, the pressure of a closed domain with no `pref`, no longer lets the mean of the solution grow until the run fails.

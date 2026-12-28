* fixed: `KOmega`, `KOmegaSST`, `KEquation` and `KOmegaLKE` convect with the mass flux of their density-weighted equations; results change where the density is not 1, and in compressible `KOmegaLKE` runs.
* fixed: Conduction in solids assembles ∇·(k∇T); it used 1/k, so transient runs, non-uniform conductivities and imposed fluxes gave wrong temperatures.
* fixed: `cpiso!` with `Euler` and `outer_loops` above 1 advanced the solution once per pass; each pass now starts from the values at the start of the step.
* fixed: The surface tension of `VOF` had opposite signs in the momentum predictor and in the pressure equation.
* fixed: The slip velocity of `Mixture` takes the unsteady acceleration ∂U/∂t of the last step; it was always zero.
* fixed: van Leer face values are second order for smooth profiles; the slope ratio lacked its -1. `VOF` and `Mixture` results change slightly.
* fixed: `MFaceBased()` limits each component of a vector by its own values; velocities were compared as whole vectors, so second-order convection with it changes.
* fixed: `HelmholtzEnergy` gives the specific heat `cp` and the expansion coefficient correctly, and no longer exchanges the latter with the entropy.
* fixed: `AMG` on a singular matrix, the pressure of a closed domain with no `pref`, no longer lets the mean of the solution grow until the run fails.
* fixed: Two faces between the same two cells, as in some polyhedral meshes, both count in the matrix; one of them was lost.
* fixed: `consistent=true` converges to the solution of the default coupling on non-orthogonal meshes with `ncorrectors` above 0 and across periodic patches.
* fixed: `consistent=true` with `Empty` patches no longer adds a false mass flux through them, which made runs fail.
* fixed: `Midpoint` pressure gradients on distributed meshes read current values of the ghost cells.
* fixed: `csimple!` limits the initial pressure gradient like every later one.
* fixed: The momentum of a `Mixture` is carried by the mass flux of its two phases, drift included; a uniform flow stays uniform while the dispersed phase settles.
* fixed: The stress of the drift in `Mixture` has the factor `ρ₁ρ₂/ρ` in place of `(ρ₁+ρ₂)/ρ`, which had the wrong units and was far too small.
* fixed: `VOF` and `Mixture` take the full pressure gradient in cells beside a fixed or periodic `p_rgh`; they took about half of it.

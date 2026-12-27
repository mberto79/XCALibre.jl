* changed: `Simulation` throws an `ArgumentError` when an LES model is combined with `time = Steady()`; LES models need `Transient()`.
* fixed: `KOmegaSST` and `KOmegaLKE` build the omega gradient with the omega gradient scheme, not the pressure scheme; results change only where the two schemes differ.
* changed: The Jacobi preconditioner, the Jacobi smoother and boundary-condition assembly read each diagonal position from the equation's stored index instead of searching the matrix row.
* fixed: Examples and the aerofoil optimisation page call `pressure_force`, `viscous_force` and `stress_tensor` with their current signatures.
* changed: `boundary_average` returns the area-weighted mean over the patch, so results change on patches with unequal faces; on a distributed mesh it averages the whole patch.
* fixed: `volume_integral`, `weighted_volume_integral`, `volume_average` and `total_volume` sum owned cells over all ranks of a distributed mesh, so distributed results change to the whole-domain value.
* removed: Source files that were never loaded (prototypes, a gmsh reader draft and its grids, an empty file, a superseded LES filter draft).

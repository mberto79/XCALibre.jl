* fixed: MRF (`RotatingFrames2D`, `RotatingFrames3D`) runs on GPU: frame data and zone mask are built on the device of the mesh, and polar output computes the rotating-frame velocity in a kernel. On CPU the MRF face flux and the polar velocity change by round-off (about 1e-17 and 2e-16).
* changed: The first run of a distributed case compiles about 5x faster (`DistributedMesh` is held by reference in every field); results are unchanged.
* fixed: A second `run!(sim)` of a compressible or density-based case continues bit for bit; before, the run start recomputed density, viscosity and fluxes from the evolved fields. `rebind!` and `update_geometry!` make the next run start afresh, and `sim.status` reads `:ready` after them.
* fixed: After `rebind!` between runs, the next run builds its first face flux from the fields; before, the rebuilt solver started from an unset flux.
* fixed: `boundary_average` runs on a GPU mesh; before, it failed with a scalar-indexing error.
* changed: `launch!`, `foreach_cell` and `foreach_face` synchronise their backend after each kernel, as the hand-written `synchronize` calls after them did; those calls are removed.

* changed: The mesh holds the face pairs of periodic patches (`mesh.connections`, `connect(mesh, [(:a, :b)])`), and the operators read the pairs there instead of from the boundary conditions.
* added: Gravity may act along the shift of a periodic pair in `VOF` and `DriftFlux`; it was refused before.
* added: `node(φ)` works on distributed meshes with periodic patches.
* fixed: The film model treats a periodic seam as an interior face; its fluxes and surface gradients across the seam were wrong (about 1% of the velocity in a ridge test).
* fixed: Least-squares gradients fit the cells across a periodic pair, bounded schemes stay bounded there, and film checkpoints mark their fluxes as oriented.
* fixed: Across a periodic pair, face kinetic energy, harmonic conductivity and `NormalGradient` take the cell on the other side; `reorder_mesh!` keeps the pairs of a connected mesh.
* fixed: `MeshWave` wall distances see the walls across a periodic pair, so turbulent periodic cases with a wall near the seam can change.
* removed: `@define_boundary`, `periodic_pair` and `PeriodicParent`: a boundary condition gives one `boundary_law`.

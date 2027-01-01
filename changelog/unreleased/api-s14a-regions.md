* added: `Simulation(regions=(...), interfaces=(...))` runs several regions, each with its own mesh, physics and numerics, on one clock.
* added: Conjugate heat transfer between solids and compressible flows with `Interface(:fluid => :wall, :solid => :outer; law=ConjugateHeat())`.
* added: `Partitioned(iterations=n)` repeats the regions in a time step until each interface balances within its `rtol`; `InterfaceBalance` monitors it.
* added: Output, monitors, checkpoints and restart by region: `sim[:solid => :T]`, one `.vtm` file per time, the OpenFOAM multi-region layout.
* added: `AbstractInterfaceLaw` for interface laws of your own, checked by `test_interface`, and `other_side(:T)` to read the other region in a boundary condition.
* fixed: `distribute` of a mesh with fewer cells than ranks.

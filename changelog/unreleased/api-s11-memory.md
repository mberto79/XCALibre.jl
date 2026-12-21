* changed: Memory per cell down by about 17% (SIMPLE + KOmega, 32³ hexahedra), results unchanged: a region's equations share one sparsity pattern, residual scratch, Krylov workspace and preconditioner vector.
* changed: A vector equation keeps its diagonal and boundary-cell rows between components, in place of three matrix copies per momentum solve.
* changed: Work arrays that live inside one call come from one pool per region. `grad(φ; buffer)` names the face values a model reads after `grad!`.
* removed: `activate_multithread`; give `Simulation(...; backend=CPU(static=true))` for NUMA first touch.
* removed: `update_equation!`, the `A0` matrix of `VectorEquation` and the `Tf` face field of the enthalpy and internal-energy models.

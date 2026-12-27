* fixed: `Source` of a constant vector read past its end; a number or a 3-vector is now a uniform value.
* added: The coefficients of `Time`, `Laplacian` and `Si`, `Source` and the case `sources` take a number or a 3-vector: `Laplacian(0.1, φ)`, `sources=(U=(0.1, 0, 0),)`.
* changed: Heat in a turbulent flow diffuses with `ν/Pr + ν_t/Pr_t`; it was `(ν + ν_t)/Pr`. The energy models take `Pr_t` (default 0.85).
* added: Walls with a wall function on `nut` take the thermal log law, for every energy model.
* added: `TotalPressure`, `TotalTemperature`, `FlowDirection` and `MassFlowInlet`, conditions of an inlet from a reservoir or of a given mass flow.
* added: `Incompressible()` takes `energy=SensibleEnthalpy(Tref=...)` with `Newtonian(...; cp, kappa)`, and joins solids by `ConjugateHeat`.
* added: `gravity` of `Incompressible` (buoyancy by `Newtonian(beta=...)`), `WeaklyCompressible` and `Compressible`, balanced with the pressure so that a fluid at rest stays at rest on any mesh.

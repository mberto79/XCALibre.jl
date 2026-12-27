* added: `CSIMPLE`, `CSIMPLEC` and `CPISO` run on distributed meshes, with `IdealGas`, `SensibleEnthalpy` and `InternalEnergy`; their OpenFOAM output is a restart source.
* added: Matrix views `diagonal`, `row_sum`, `neighbour_sum` and `rhs` of a solved equation, and `add_flux!(flux, term, equation)`, the face flux of an assembled term.
* added: `restart_flux(solver)` algorithm trait: the face flux written with the results so that they restart a run exactly.
* changed: Checkpoints write the face flux `oriented`, so OpenFOAM tools read it with the right sign; older checkpoints still restart.
* changed: Each equation residual is one reduction (two device synchronisations fewer per solve).
* removed: `magnitude2!`; use `magsqr` of a tensor.
* added: `surface_sum!(g, result, mesh; op, init)`, a reduction over the faces of each cell, and `reconstruct!(Reconstruction(mesh), U, flux)`, the cell vectors fitting a face flux.
* changed: `VOFPISO` refuses a rotating zone; interface transport in a moving frame is not verified.
* fixed: Periodic pairs of a `-Divergence` term with `Upwind`, `LUST` or `LUSTLU` now upwind by the flux, as interior faces do.
* fixed: The help of `Simulation`, `Region`, `Equation`, `Bound`, `DistributedMesh` and `Configuration` shows their docstrings again; `check_conventions` flags a docstring detached by a comment.

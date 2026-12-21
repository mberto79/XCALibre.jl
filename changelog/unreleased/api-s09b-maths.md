* added: `CSIMPLE`, `CSIMPLEC` and `CPISO` run on distributed meshes, with `IdealGas`, `SensibleEnthalpy` and `InternalEnergy`; their OpenFOAM output is a restart source.
* added: Matrix views `diagonal`, `row_sum`, `neighbour_sum` and `rhs` of a solved equation, and `add_flux!(flux, term, equation)`, the face flux of an assembled term.
* added: `restart_flux(solver)` algorithm trait: the face flux written with the results so that they restart a run exactly.
* changed: Checkpoints write the face flux `oriented`, so OpenFOAM tools read it with the right sign; older checkpoints still restart.
* changed: Each equation residual is one reduction (two device synchronisations fewer per solve).
* removed: `magnitude2!`; use `magsqr` of a tensor.

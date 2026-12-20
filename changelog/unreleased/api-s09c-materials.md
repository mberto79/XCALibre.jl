* fixed: `HeatConduction` assembles `∇·(κ∇T)` with the conductivity, not its inverse; transient conduction with `κ ≠ 1` and conduction with a heat source change.
* added: Property laws `Polynomial(:T, coeffs)`, `LogPolynomial(:T, coeffs)` and `Tabulated(:T, xs, ys)`, evaluated per cell in the field precision; `Sutherland` is one of them.
* added: `ConductingSolid` takes a law for `rho`, `cp` and `kappa`; `IdealGas` for `nu` or `mu`, and a constant `mu` (`ν = μ/ρ` per cell).
* added: `test_material` checks the laws of a material and runs on materials with laws.
* breaking: `MaterialCoefficients`, `material_coefficients`, `Aluminium()`, `Steel()` and `Copper()` are replaced by `cryogenic_properties(:aluminium)` (`:steel`, `:copper`), laws `cp` and `kappa`.
* breaking: `IdealGas` takes the conductivity only as `kappa = PrandtlNumber(Pr)`.

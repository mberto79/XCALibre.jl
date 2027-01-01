* fixed: `HeatConduction` assembles `∇·(κ∇T)` with the conductivity, not its inverse; transient conduction with `κ ≠ 1` and conduction with a heat source change.
* added: Property laws `Polynomial(:T, coeffs)`, `LogPolynomial(:T, coeffs)` and `Tabulated(:T, xs, ys)`, evaluated per cell in the field precision; `Sutherland` is one of them.
* added: `ConductingSolid` takes a law for `rho`, `cp` and `kappa`; `IdealGas` for `nu` or `mu`, and a constant `mu` (`ν = μ/ρ` per cell).
* added: `test_material` checks the laws of a material and runs on materials with laws.
* breaking: `MaterialCoefficients`, `material_coefficients`, `Aluminium()`, `Steel()` and `Copper()` are replaced by `cryogenic_properties(:aluminium)` (`:steel`, `:copper`), laws `cp` and `kappa`.
* breaking: `IdealGas` takes the conductivity only as `kappa = PrandtlNumber(Pr)`.
* added: `IdealGas(cp = <law>, R = ...)`, a thermally perfect gas: `he = ∫cₚ dT`, its inverse by Newton, `γ = cₚ/(cₚ - R)` per cell; fixed temperatures, `ψ` and midpoint steps read the same law.
* added: `IdealGas` takes `R` instead of `gamma`.
* added: Laws integrate (`integral`), in closed form for `Polynomial` and `Tabulated`; a law minus a constant is a law (`cp - R`).
* changed: `IdealGas` declares the face field `gammaf`; `Godunov()` refuses a law of `cp`.
* fixed: A law of `T` in a material with no energy model is refused at bind for every law, not only `Sutherland`.
* added: `Laplacian(K, φ)` with a symmetric tensor face coefficient (`FaceTensor`): the normal diffusivity `n·K·n` implicit, the cross diffusion explicit at interior, boundary and periodic faces.
* added: `ConductingSolid(kappa = Orthotropic(kx, ky, kz; axes = Cartesian(e1, e2) | Cylindrical(axis, origin)))`; `face_conductivity(material, mesh)` gives the conduction coefficient.
* changed: `TwoPhaseMixture` derives `rho`, `rhof`, `nu` and `nuf` from `alpha` itself (μ-weighted ν, also at start-up); `VOFPISO` no longer writes material fields.
* breaking: `update_mixture_properties!`, `blend_properties!` and `blend_mixture!` are removed; `TwoPhaseMixture` refuses phases other than `Newtonian`.
* added: Boundary conditions and sources of a field owned by a `Scoped` model read the names that model reads under its scope.
* added: `flow = PrescribedMotion(RigidRotation(omega, axis; origin))`, a body moving with a given velocity: owns `U` and its volume flux `phif`, solves nothing; with `Conduction()` it runs `HeatConduction()`, which convects `T` by the flux.
* added: `face_flux!(ϕ, mesh, u)`, the face flux `u(x_f)⋅S_f` of a velocity given pointwise; `ConductingSolid` declares the face field `rhocpf`.

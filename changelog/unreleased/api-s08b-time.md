* added: `CrankNicolson()` (midpoint form) and `GeneralizedAlpha(ρ∞)` time schemes for PISO, CPISO and transient LAPLACE: each step is solved at tⁿ⁺ᵅᶠ and advanced to tⁿ⁺¹; second order in U, p, ρ and T.
* changed: Crank–Nicolson results change: the written pressure is the value at tⁿ⁺¹, conduction is the trapezoidal rule, and the first step is backward Euler.
* changed: `ddt_correction!` weighs the old face fluxes without a per-step damping in every scheme, so a transient run's steady state no longer depends on Δt; transient results with a pressure equation change.
* changed: Euler `Time` terms read the old levels the driver keeps on every outer pass; results change with `outer_loops > 1` and under `Godunov` with turbulence.
* changed: `CPISO` linearises the density about each pass start, ρ = ρ⁰ + χ(p − p⁰), and solves energy after pressure; outer passes converge and transient compressible results change.
* added: `pressure_compressibility(energy, ψ, γ)`, the ∂ρ/∂p an energy model gives the `CPISO` pressure equation: ψ/γ for `SensibleEnthalpy`, ψ for `InternalEnergy`.
* changed: The face-flux correction of a compressible mass flux uses the face value of rD·ρ, as a volume flux does.
* changed: The driver calls `start!` of the models, then of the algorithm, then `derived!` of every model whose derived fields (ν_t) the case did not give.
* fixed: `he` follows a temperature set with `initialise!(sim, :T, v)` after the simulation is built, or read from a restart that holds `T` only.
* changed: `InternalEnergy` viscous dissipation reads the momentum's cell μ_eff; the `mueff_cell` field is removed.
* added: The film flow declares `mdotf`, so flux-dependent boundary conditions such as `InletOutlet` bind in film regions.
* changed: `CPISO` refuses a steady run with a message pointing to `CSIMPLE`.
* changed: `discretise!` takes the old levels as a tuple, `(φ,)`, also for a single level.
* added: `advanced!(model)`, the derived fields after a midpoint step advanced the solved ones (default `derived!`); a case that gives `nut` keeps it on the first iteration, one that omits it gets ν_t (and the algorithm's ν_eff) from `derived!`.
* fixed: `CPISO` predicts the density of the momentum time term from continuity on the first pass; a one-pass run no longer drops U∂ρ/∂t (Euler converges to the reference).

* breaking: `Physics(; time, domain, flow, material, turbulence, energy, sources, models)` describes the physics with parameters only; the `Simulation` allocates the fields at bind (`declare`).
* breaking: flows `Incompressible()`, `WeaklyCompressible()`, `Compressible()`, `VOF(; gravity)`, `DriftFlux(; diameter, gravity)`, `EFM(; sigma, beta, theta_m, gravity, ...)`; solids and fluids at rest give none.
* breaking: materials `Newtonian(; nu|mu, rho)`, `IdealGas(; cp, gamma, nu|mu=Sutherland(...), kappa=PrandtlNumber(Pr))`, `ConductingSolid(; rho, cp, kappa)`, `TwoPhaseMixture(; sigma, phase1=..., phase2=...)`.
* breaking: turbulence and energy models are given plain (`KOmega()`, `SensibleEnthalpy(Tref=...)`); laminar when `turbulence` is omitted with a flow.
* added: `SensibleEnthalpy(T_limits=(Tmin, Tmax))` and `InternalEnergy(T_limits=...)` clamp the temperature after each energy solve (today `solvers.he.limit`).
* added: `structure=` and per-phase `turbulence`/`energy` are reserved: `Physics` refuses them with a message.
* changed: `VOFPISO(cAlpha=...)` holds the interface compression; `Godunov()` and `SIMPLE_MRF()` accept the flows they solve.
* changed: the 0.7 `Physics(fluid=..., solid=..., momentum=...)` is translated into the description until the cutover removes it.

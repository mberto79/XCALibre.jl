* added: the model contract (`fields`, `dependencies`, `setup`, `update!`), `Physics(...; models=(...))` and `ModelLoop`; `Every`, `At`, `Scoped` and `lagged` schedule, place, rename and lag models.
* added: materials `Newtonian`, `IdealGas`, `ConductingSolid` and `Sutherland`, which own the fluid and solid properties; `compressible(flow)`.
* added: `TotalEnergy` energy model (`Energy{TotalEnergy}()`); `Godunov`, `FilmPISO` and `VOFPISO` name today's algorithms.
* added: SI dimensions on every field (`FieldSpec(...; units)`, `SI`, `field_units`); OpenFOAM `dimensions` come from them, so `p` is written in Pa in a compressible case.
* added: monitors declare their fields with `fields(monitor)` (`FieldSpec`, `Like{name}`); the simulation allocates them and `setup` binds.
* added: `Pointwise(f, fields...)`, a field computed where it is read; `symm`, `skew`, `magsqr`; `BoundaryCell`; `zero(φ)` for every mesh field.
* added: `test_model` (a rebuilt `setup` and a restored snapshot repeat the run bit for bit), `model_case`, `test_material`; `docs/templates/model_template.jl` and `pde_template.jl`; the contributor guide on models.
* changed: KOmegaLKE results change by round-off (relative 6e-13), KEquation by round-off (4.5e-16), and the internal-energy temperature by one rounding; KOmegaLKE runs on several ranks.
* changed: bind checks the energy model against the algorithm: `TotalEnergy()` only with `Godunov()`, no energy model with a film flow (`EFM`).
* changed: the first run of a case compiles faster (the bound models, equations and regions are passed by reference).
* fixed: `rebind!` keeps the run log, the region's declared and shared fields, and the models' state.
* removed: `update_viscosity!`, `initialise`, `energy!`, `turbulence!`, `eddy_viscosity!`, `explicit_fields`, `temperature_to_energy!`, `energy_to_temperature!`, `energy_clamp!`, `inner_product!`, `double_inner_product!`, `magnitude!` (internal steps now done by the models and materials).

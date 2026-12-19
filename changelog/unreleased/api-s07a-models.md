* added: the model contract. A model is a parameter struct with `fields` (`FieldSpec`, `ScalarSpec`, `PatchFieldSpec`), `dependencies` by registry name, `setup` and `update!`; `Physics(...; models=(...))` runs models of your own, alone on `ModelLoop` or after a flow algorithm. `Every(n, model)`, `At(slot, model)`, `Scoped(:name, model)` and `lagged(:name)` place, schedule, rename and lag them; a model's `max_dt` limits the time step.
* added: materials `Newtonian`, `IdealGas`, `ConductingSolid` and `Sutherland`, which own the fluid and solid properties; `compressible(flow)`.
* added: `TotalEnergy` energy model (`Energy{TotalEnergy}()`); `Godunov`, `FilmPISO` and `VOFPISO` name today's algorithms.
* added: SI dimensions on every field (`FieldSpec(...; units)`, `SI`, `field_units(region, name)`); OpenFOAM output takes its `dimensions` from them. A compressible case without `rho` in its output now writes `p` in Pa, a VOF face flux in m³/s, and monitor averages carry the dimensions of their source.
* added: monitors declare their fields with `fields(monitor)` (`FieldSpec`, `Like{name}`); the simulation allocates them and `setup` binds.
* added: `Pointwise(f, fields...)`, a field computed where it is read; `symm`, `skew`, `magsqr`; `BoundaryCell`; `zero(φ)` for every mesh field.
* added: `test_model` (with the restart-completeness check: a rebuilt `setup` and a restored snapshot repeat the run bit for bit), `model_case`, `cavity_case(models=...)`, `test_material`; `docs/templates/model_template.jl` and `pde_template.jl`; the contributor guide section on models.
* changed: KOmegaLKE results change by round-off (relative 6e-13), KEquation by round-off (4.5e-16), and the internal-energy temperature by one rounding; KOmegaLKE runs on several ranks.
* changed: a film flow (`EFM`) refuses an enthalpy or internal-energy model, naming `Energy{Isothermal}()`.
* changed: the first run of a case compiles faster (the bound models, equations and regions are passed by reference).
* fixed: `rebind!` keeps the run log, the region's declared and shared fields, and the models' state.
* removed: `update_viscosity!`, `initialise`, `energy!`, `turbulence!`, `eddy_viscosity!`, `explicit_fields`, `temperature_to_energy!`, `energy_to_temperature!`, `energy_clamp!`, `inner_product!`, `double_inner_product!`, `magnitude!` (internal steps now done by the models and materials).

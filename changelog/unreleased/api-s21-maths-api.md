* added: `@maths` functions state models, algorithms, conditions, sources, monitors and components as their equations. The signature names what is used; the framework finds, allocates and keeps it current.
* added: In them `=` names a formula and `.=` stores it, over `grad`, `div`, `mean`, `old`, `ddt`, `normal_gradient`, `convected`, `driving_force`, `split_pressure` and others; `@cells` and `@faces` write loops.
* added: Fields count their writes: gradients, face values, coefficients and ghost cells are made again only when what they read has changed. `wrote!(φ)` counts a write made by hand.
* added: `@maths source((; hv, T_inf)::Cooling) = (hv*T_inf, -hv)` gives the constant part of a source and the part proportional to the unknown.
* added: `test_model`, `test_monitor` and `test_algorithm` check that no value is read stale; `docs/templates/k_omega_both_ways.jl` writes one model with formulas and with loops.
* changed: The schemes a case names for a field always win over the defaults of its algorithm, for the volume fraction of a two-phase flow too.
* changed: The turbulent kinetic energy equation reads the specific dissipation just solved in its pass.
* changed: `div` of a face formula evaluates each face once.
* fixed: Flows driven by buoyancy or surface tension keep a fluid at rest beside a boundary of given pressure that lets it enter, and on periodic pairs.
* fixed: A condition whose parameters are functions of time follows it where it sets wall cells, and across interfaces.
* fixed: The flux of a thin film that carries its momentum is what moved its thickness, at an outlet and across a periodic pair too.

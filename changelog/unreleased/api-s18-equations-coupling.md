* breaking: The equations of a flow name one flux: `mdotf` is always the mass flux and `phif` the volume flux. An `Equation` with a density in its rate and a volume flux in its convection, or the reverse, is refused.
* changed: Flow algorithms give their equations the region alone: name, conditions, schemes and solver settings come from it.
* added: `Periodic(:a, :b; axis, origin)` joins the two cuts of a sector, turned about an axis, in every algorithm and operator, on CPU, GPU and distributed meshes.
* changed: Periodic pairs carry the interpolation weights and the non-orthogonal correction of interior faces, so results on skewed periodic patches change.
* fixed: Boundary and initial vectors may be given as tuples, `(0, 0, 0)`; they failed inside a kernel before.
* added: `Monolithic()` solves the energy of regions joined by `ConjugateHeat` as one linear system, so the interface takes no iterations and its heat fluxes balance in every step.
* breaking: `Monolithic()` is the default `coupling` of a `Simulation` with regions; `Partitioned(passes=n)` solves them in turn as before.
* added: An interface law gives `implicit_exchange` to be solved implicitly; without it the field is exchanged between the solves of the regions.

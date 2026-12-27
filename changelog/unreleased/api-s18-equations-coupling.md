* breaking: The equations of a flow name one flux: `mdotf` is always the mass flux and `phif` the volume flux. An `Equation` with a density in its rate and a volume flux in its convection, or the reverse, is refused.
* changed: Flow algorithms give their equations the region alone: name, conditions, schemes and solver settings come from it.

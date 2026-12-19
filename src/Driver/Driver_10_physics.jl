# NEW SECTION: the parts of Physics on the driver

# the region models of a declared Physics: energy first (its equation comes before the turbulence ones), the
# material after the turbulence model, whose properties it updates, then `models=`
region_models(m::Physics) = (_model(m.energy)..., _model(m.turbulence)..., _model(m.material)..., map(params, m.models)...)
_model(::Nothing) = ()
_model(d::Declared) = (d.params,)

"""
    default_algorithm(physics)

The algorithm of a case that names none: asked of the flow, then the energy model, for the time model of
`physics`; `ModelLoop()` when only `models=` is given.
"""
default_algorithm(m::Physics) = something(default_algorithm(params(m.flow), m.time),
    default_algorithm(params(m.energy), m.time), isempty(m.models) ? nothing : ModelLoop(), Some(nothing))

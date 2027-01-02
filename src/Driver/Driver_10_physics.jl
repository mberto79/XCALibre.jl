# NEW SECTION: the parts of Physics on the driver

# a prescribed flow (its fields set before any equation reads them), then energy (its equation precedes the turbulence
# ones), the material after the turbulence model it updates
region_models(m::Physics) = (_flow(m.flow)..., _model(m.energy)..., _model(m.turbulence)..., _model(m.material)...,
    map(params, m.models)...)
_model(::Nothing) = ()
_model(d::Declared) = (d.params,)
_flow(f) = f !== nothing && prescribed(params(f)) ? _model(f) : ()

"""
    default_algorithm(physics)

The algorithm of a case that names none: asked of the flow, then the energy model, for the time model of
`physics`; `ModelLoop()` when only `models=` is given.
"""
default_algorithm(m::Physics) = something(default_algorithm(params(m.flow), m.time),
    default_algorithm(params(m.energy), m.time), isempty(m.models) ? nothing : ModelLoop(), Some(nothing))

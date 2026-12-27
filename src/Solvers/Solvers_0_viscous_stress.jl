# the stress term with its cell view declared on the region
function viscous_stress(state, mu, U, cell)
    cell_view!(state.region, mu, cell)
    restart_data!(state.region, :stress_viscosity, mu) # the end of a step updates it for the next
    ViscousStress(mu, U)
end

# the gradients of momentum and pressure: ∇p, and ∇U for the stress term and LinearUpwind; ∇U's face
# values are momentum.Uf, so the last ∇U of a step (turbulence update) leaves Uf the step's face velocity
# bound on the region, so the models' grad(U) is this one; the solver computes it after each correction
function flow_bindings(state, fields; pf)
    U, p = fields
    bindings = Bindings(state.region, merge(state.region.fields, fields))
    bindings, bind!(bindings, grad(p; buffer=pf)), kept!(bind!(bindings, grad(U; buffer=state.model.flow.Uf)))
end

# read by the next iteration before it rewrites them (the flow model declares them from 7a); the flux named phi,
# as region.fields.mdotf is the flux kept for a later run!(model, config)
function flow_restart_data!(region, mdotf, ∇p, gradU)
    restart_data!(region, :phi, mdotf; oriented=true)
    foreach(((n, f),) -> restart_data!(region, n, f), (:gradU => gradU.result, :gradp => ∇p.result))
end

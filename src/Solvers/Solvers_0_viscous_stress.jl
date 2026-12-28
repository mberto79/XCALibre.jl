# the stress term with its cell view declared on the region
function viscous_stress(state, mu, U, cell)
    cell_view!(state.region, mu, cell)
    restart_data!(state.region, :stress_viscosity, mu) # the end of a step updates it for the next
    ViscousStress(mu, U)
end

# ∇U for the stress term, LinearUpwind and the models that read it; its face values are momentum.Uf, so the last ∇U of a
# step leaves Uf the step's face velocity. The solver computes it after each correction
velocity_gradient(region, (; U, Uf)) = kept!(bind!(region, grad(U; buffer=Uf)))

# read by the next iteration before it rewrites them (the flow model declares them from 7a); the flux named phi,
# as the flux among the region's fields is kept for a later run!(model, config)
function flow_restart_data!(region, flux, gradU, ∇p)
    flow_restart_data!(region, flux, gradU)
    restart_data!(region, :gradp, ∇p.result)
end
flow_restart_data!(region, flux, gradU) = (restart_data!(region, :phi, flux; oriented=true); restart_data!(region, :gradU, gradU.result))

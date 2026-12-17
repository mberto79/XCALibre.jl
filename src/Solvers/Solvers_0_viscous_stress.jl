"""
    prime_face_nut!(model, boundaries, time, config)

Set the face eddy viscosity from the current cell values at the start of every run, as
`turbulence!` does: interpolated to the faces, boundary values from the conditions, and the
wall-function values on wall faces. `turbulence!` updates the face values only after the first
momentum solve, so without this the first iterations would see face values that do not match
the cell ν_t: zero after initialisation, or values left by an earlier run on fields since
re-initialised. The face ν_t enters the effective viscosity of the implicit Laplacian, and the
explicit transpose stress reads the cell ν_t; a mismatch leaves the first iterations with the
wrong diffusion and can make the explicit part dominate, which can trigger a divergence.
"""
function prime_face_nut!(model, boundaries, time, config)
    turbulence = model.turbulence
    hasproperty(turbulence, :nut) && hasproperty(turbulence, :nutf) &&
        hasproperty(boundaries, :nut) || return nothing
    (; nut, nutf) = turbulence
    interpolate!(nutf, nut)
    correct_boundaries!(nutf, nut, boundaries.nut, time, config)
    # wall faces take their wall-function value (zero below yPlusLam), not the cell value
    ModelPhysics.correct_eddy_viscosity!(nutf, boundaries.nut, model, config)
    nothing
end

# the stress term with its cell view declared on the region, as the flow model will from stage 7a;
# the case option transpose_stress=false leaves out the explicit part
function viscous_stress(state, mu, U, cell)
    cell_view!(state.region, mu, cell)
    restart_data!(state.region, :stress_viscosity, mu) # the end of a step updates it for the next
    get(state, :transpose_stress, true) ? ViscousStress(mu, U) : _viscous_stress(mu, U, nothing, false)
end

# the gradients of momentum and pressure: ∇p, and ∇U for the stress term and LinearUpwind; ∇U's face
# values are momentum.Uf, so the last ∇U of a step (turbulence update) leaves Uf the step's face velocity
function flow_bindings(state, fields; pf)
    (; schemes, boundaries) = state.config
    U, p = fields
    bindings = Bindings(; region=state.region, schemes, boundaries, fields)
    bindings, bind!(bindings, grad(p; buffer=pf)), bind!(bindings, grad(U; buffer=state.model.momentum.Uf))
end

# read by the next iteration before it rewrites them (the flow model declares them from 7a); the flux under OpenFOAM's
# name, as region.fields.mdotf is the flux kept for a later run!(model, config)
flow_restart_data!(region, mdotf, ∇p, gradU) =
    foreach(((n, f),) -> restart_data!(region, n, f), (:phi => mdotf, :gradU => gradU.result, :gradp => ∇p.result))

"""
    prime_face_nut!(model, boundaries, config)

Set the face eddy viscosity from the current cell values at the start of every run, as
`turbulence!` does: interpolated to the faces, boundary values from the conditions, and the
wall-function values on wall faces. `turbulence!` updates the face values only after the first
momentum solve, so without this the first iterations would see face values that do not match
the cell ν_t used by the explicit transpose stress: zero after initialisation (the implicit
Laplacian then holds ν alone while the explicit term carries the initial ν_t, typically
10³-10⁴ ν), or values left by an earlier run on fields since re-initialised. Either makes the
explicit part dominate the first iterations, which can trigger a divergence.
"""
function prime_face_nut!(model, boundaries, config)
    turbulence = model.turbulence
    hasproperty(turbulence, :nut) && hasproperty(turbulence, :nutf) &&
        hasproperty(boundaries, :nut) || return nothing
    (; nut, nutf) = turbulence
    interpolate!(nutf, nut)
    correct_boundaries!(nutf, nut, boundaries.nut, zero(_get_float(nut.mesh)), config)
    # wall faces take their wall-function value (zero below yPlusLam), not the cell value
    ModelPhysics.correct_eddy_viscosity!(nutf, boundaries.nut, model, config)
    nothing
end

# the stress term with its cell view declared on the region, as the flow model will from stage 7a;
# `explicit=false` (a solver's transpose_stress=false) leaves out the explicit part
function viscous_stress(region, mu, U, cell, explicit)
    cell_view!(region, mu, cell)
    explicit ? ViscousStress(mu, U) : _viscous_stress(mu, U, nothing, false)
end

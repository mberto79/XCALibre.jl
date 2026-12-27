export update_nueff!

# gravity acts the same on both sides of rotational `Periodic` patches only along their axis
checked_gravity(mesh, ::Nothing) = nothing
function checked_gravity(mesh, g)
    global_any(!keeps(mesh, g), mesh) && throw(ArgumentError("the gravity $(Tuple(g)) is not along the axis of the rotational " *
        "`Periodic` patches: the flow is not periodic"))
    g
end

# NEW SECTION: effective viscosity

# ν_eff = ν + ν_t on faces; without a turbulence model ν_t = 0
update_nueff!(nueff, nu, turbulence) = (nutf = _nutf(turbulence); @. nueff = nu + nutf; nothing)
# ν_t of a turbulence model on faces; zero without one
_nutf(turbulence) = turbulence.nutf
_nutf(::Nothing) = ConstantScalar(false)

# the face dynamic viscosity from the current density and kinematic viscosity
function update_effective_viscosity!(model, nueff, mueff)
    update_nueff!(nueff, model.material.nuf, model.turbulence)
    @. mueff = model.material.rhof*nueff
    nothing
end

# NEW SECTION: pressure correction

# the old flux the faces of a transient run keep: what the algorithm asks, or what suits the turbulence model
face_memory(algorithm, model) = something(algorithm.flux_memory, default_flux_memory(params(model.turbulence)))

"""
    correct_pressure!(solver; final=false, first=true)

One corrector of a segregated algorithm: the flux of `H/a_P`, the pressure that makes it satisfy continuity, and the flux
and velocity of that pressure. `solver` holds the elimination `m` of the velocity, the `flux` continuity constrains, its
divergence `div_flux` and the equation `p_eqn`; `predicted_flux!(solver)` makes the flux. A corrector that is not the `first`
of a pass reads the pressure gradient that the one before left.
"""
function correct_pressure!(solver; final=false, first=true)
    (; U, flux, div_flux, m, p_eqn) = solver
    predicted_flux!(solver)
    div!(div_flux)
    pressure!() = solve!(p_eqn; reference=solver.params.pref)
    first || !isnothing(solver.buoyancy) || reads_velocity(p_eqn.method.grad) ? pressure!() : kept!(pressure!, p_eqn.method.grad)
    add_flux!(flux, p_eqn; fixed=solver.config.boundaries.U) # of the pressure before its relaxation
    correct!(U, m, p_eqn; final)
end

# the gradients of the corrected flow, read by the models and the next momentum solve; the face values of ∇U are
# momentum.Uf, which a condition of p may read (a total pressure)
function corrected_gradients!((; gradU, ∇p))
    grad!(gradU)
    reads_velocity(∇p) && grad!(∇p)
end
reads_velocity(∇p) = any(bc -> depends(bc) && !isdisjoint(values(reads(bc)), (:U, :Uf)), ∇p.bcs)

# NEW SECTION: what the segregated algorithms of a flow of constant density share, and those of a mixture, whose volume flux satisfies the same continuity

@maths start!((; U, phif)::IncompressibleFamily) = phif .= flux(U)

# the pressure p that makes the flux of the velocity H - r∇p satisfy continuity, then the flux and the velocity of it; b: the force on the faces beside p
@maths function correct_pressure!((; U, phif, pref, ncorrectors)::Union{Segregated,TwoPhasePISO}, U_eqn, b, p; final=false, coupling...)
    H, r = split_pressure(U_eqn, phif; coupling...)
    p_eqn = -Laplacian(r, p) == -div(phif)
    phif .= flux(H) + flux(r*b)
    solve!(p_eqn; reference=pref, correctors=ncorrectors)
    phif .= phif + flux(p_eqn)
    relax!(p_eqn; final)
    U .= H - r*grad(p; beside=b)
end

# the old flux the faces of a transient run keep: what the algorithm asks, or what suits the turbulence model
face_memory((; params, region)) = something(params.flux_memory, default_flux_memory(ModelFramework.params(region.models.turbulence)))

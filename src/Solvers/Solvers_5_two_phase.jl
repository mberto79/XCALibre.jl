# NEW SECTION: what VOFPISO and DriftFluxPISO share: the volume fraction and its mass flux, and p_rgh = p - ρg⋅x

const TwoPhasePISO = Union{VOFPISO,DriftFluxPISO}
built_on(::Type{<:TwoPhasePISO}) = :flow
slots(::Type{<:TwoPhasePISO}) = (BeforeFlow(), AfterPhase(), AfterCorrection(), AfterFlow())
supports(::Type{<:TwoPhasePISO}, ::SteadyState) = false
restart_flux(solver::Bound{<:TwoPhasePISO}) = solver.phif
fields(::TwoPhasePISO) = _phase_fluxes()
_phase_fluxes() = (alpha_flux=work_field(FaceScalarField; units=SI.volume_flux), beta_flux=work_field(FaceScalarField; units=SI.volume_flux)) # of each phase

phase_densities(material) = map(phase -> phase.rho, values(material.phases)) # alpha is the fraction of the first phase

@maths function start_phases!((; U, phif, alpha, alphaf, self)::TwoPhasePISO)
    once(refuse_moving_frame, self)
    alphaf .= mean(alpha)
    update_models!(self, AfterPhase()) # the mixture of the first α, before the models that read it
    phif .= flux(U)
end

# the fraction over the step, the fluxes of the phases that moved it, and with them the mass flux: one flux carries ρ and ρU of the mixture
@maths function advance_fraction!((; alpha, alphaf, phif, alpha_flux, beta_flux, mdotf, material, self)::TwoPhasePISO, α_eqn, bounds)
    advance!(α_eqn; integrator=FEuler(), bounds)
    alpha_flux .= flux(α_eqn)
    beta_flux .= phif - alpha_flux
    alphaf .= convected(alpha, phif)
    ρ₁, ρ₂ = phase_densities(material)
    mdotf .= ρ₁*alpha_flux + ρ₂*beta_flux
    update_models!(self, AfterPhase()) # the mixture of the new α
end

# U predicted with p_rgh, the weight and the force F along the normals, then `inner_loops` corrections
@maths function piso_step!((; p, p_rgh, rho, alpha, gravity, centre, material, inner_loops, self)::TwoPhasePISO, U_eqn, F; mass_drift=false)
    g = once(checked_gravity, mesh(self.region), gravity)
    ρ₁, ρ₂ = phase_densities(material)
    b = driving_force(F - (ρ₁ - ρ₂)*(g ⋅ centre)*normal_gradient(alpha), p_rgh; head=rho*(g ⋅ centre))
    solve!(U_eqn; force=-grad(p_rgh; less=b))
    for i ∈ 1:inner_loops
        correct_pressure!(self, U_eqn, b, p_rgh; memory=face_memory(self), final=last_pass(self) && i == inner_loops, mass_drift)
    end
    p .= p_rgh + rho*(g ⋅ centre)
end
refuse_moving_frame(self) = moving_frame(self.region) && throw(ArgumentError("$(nameof(typeof(self.params))) takes no rotating zone: the transport " *
    "of the volume fraction in a moving frame is not verified; use PISO for a single-phase flow"))

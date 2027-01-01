# the energy of a two-phase flow, which `SensibleEnthalpy` becomes there: ∂(ρh)/∂t + ∇⋅(Σₖ Fₖhₖ) = ∇⋅(κ∇T) + S with
# ρh = Σₖ αₖρₖhₖ(T), Fₖ the mass flux of phase k and hₖ its enthalpy, latent heat included. The unknown is T: where the cₚ
# of the phases differ, κ/cₚ ∇h is no heat flux and ρϕ h is not Σₖ Fₖhₖ, so a uniform T would not stay uniform
struct MixtureEnthalpy{T,L,P,M} <: AbstractEnergyModel
    Tref::T
    T_limits::L
    Pr_t::P
    melting::M # of the phase that melts, or `nothing`
end
units(::Type{<:MixtureEnthalpy}) = units(SensibleEnthalpy)
_energy(e, flow, material) = e
_energy(e::SensibleEnthalpy, ::AbstractMultiphase, material::TwoPhaseMixture) = MixtureEnthalpy(e.Tref, e.T_limits, e.Pr_t, melting(material))

fields(m::MixtureEnthalpy) = (T=FieldSpec(ScalarField; units=SI.temperature, predicted=false),
    Tf=face_values(FaceScalarField, :T; units=SI.temperature), T_l=work_field(ScalarField; units=SI.temperature),
    he=FieldSpec(ScalarField; units=SI.specific_energy, solved=false, predicted=false),
    rhoh=FieldSpec(ScalarField; units=SI.pressure, solved=false, output=false),
    kappaf=work_field(FaceScalarField; units=SI.conductivity), _melt_fields(m.melting)...)
_melt_fields(::Nothing) = (;)
_melt_fields(::Melting) = (f_l=FieldSpec(ScalarField; units=SI.dimensionless, solved=false, predicted=false),
    alpha_solid=FieldSpec(ScalarField; units=SI.dimensionless, solved=false, predicted=false))
slot(::MixtureEnthalpy) = AfterCorrection()

# ∂(ρh)/∂t + ∇⋅(Σₖ Fₖhₖ) = ∇⋅(κ∇T) about the temperature T_l: ρh = ρh(T_l) + C(T - T_l), and hₖ = hₖ(Tₖ) + cₖ(T_f - Tₖ) with the temperature Tₖ that Fₖ brings
@maths function energy_equation((; T, T_l, alpha, rhoh, alpha_flux, beta_flux, kappaf, Tref, material)::MixtureEnthalpy)
    a, b = values(material.phases)
    F₁, F₂ = a.rho*alpha_flux, b.rho*beta_flux
    T₁, T₂ = upwind(T, F₁), upwind(T, F₂)
    c₁, c₂ = specific_heat.(a, T₁), specific_heat.(b, T₂)
    known = F₁*(enthalpy.(a, T₁, Tref) - c₁*T₁) + F₂*(enthalpy.(b, T₂, Tref) - c₂*T₂)
    # the mass a phase gains, by a source of α or the tolerance of the pressure equation, has the enthalpy at T
    gained = enthalpy.(a, T, Tref)*(a.rho*ddt(alpha) + div(F₁)) + enthalpy.(b, T, Tref)*(div(F₂) - b.rho*ddt(alpha))
    Time(apparent_capacity.(material, alpha, T), T; from=T_l) + Divergence(F₁*c₁, T) + Divergence(F₂*c₂, T) - Laplacian(kappaf, T) ==
        gained - ddt(rhoh) - div(known)
end

# the temperature of the pass, by Newton steps in T where ρh(T) is not linear
@maths function update!((; T, alpha, nu, nut, kappa, kappaf, Pr_t, material, self)::MixtureEnthalpy)
    once(refuse_bounded, self.region, T)
    c = heat_capacity.(material, alpha, T)
    kappaf .= mean(kappa; scheme=Harmonic()) + c*eddy_diffusivity(nut, nu*c/kappa; Pr_t) # no eddy carries latent heat along ∇T
    converged = false
    for _ ∈ 1:20
        linearise!(self)
        solve!(energy_equation(self); relaxation=nothing)
        converged = solved!(self)
        converged && break
    end
    converged || not_converged(self)
end
refuse_bounded(region, T) = bounded(schemes_of(region, T).divergence) && throw(ArgumentError("schemes.T: `Bounded(...)` drops T ∇⋅F, part of the energy " *
    "the phases carry: give the convection scheme alone"))
not_converged(self) = is_report_rank(mesh(self.region)) && @warn "The temperature of the two-phase energy equation is not converged after 20 Newton steps: " *
    "reduce the time step or tighten `solvers.T`" maxlog=1

@maths function linearise!((; T, T_l, alpha, rhoh, Tref, material)::MixtureEnthalpy)
    T_l .= T
    rhoh .= enthalpy_density.(material, alpha, T, Tref)
end

# ρh takes the change the equation gave it, so the energy is conserved to the tolerance of the linear solver however many steps are taken; T follows from it. Whether
# it is the T of the equation, which ends the Newton steps
@maths function solved!((; T, T_l, alpha, rhoh, Tref, T_limits, material)::MixtureEnthalpy)
    change = zero(value_type(T))
    if !is_linear(material)
        rhoh .= rhoh + apparent_capacity.(material, alpha, T_l)*(T - T_l)
        T_l .= temperature.(material, alpha, rhoh, Tref, T_l)
        change = maximum(relative_change.(T, T_l))
        T .= T_l
    end
    isnothing(T_limits) || (T .= clamp(T, T_limits...))
    change <= max(1e-6, 100eps(value_type(T)))
end

# what follows from T and α: ρh, whose old level the driver keeps, the specific enthalpy and the melt
@maths function derived!((; T, alpha, rhoh, he, Tref, material, melting, self)::MixtureEnthalpy)
    rhoh .= enthalpy_density.(material, alpha, T, Tref)
    he .= rhoh/density.(material, alpha)
    isnothing(melting) || melt!(self)
end
# the liquid fraction of the phase that melts, and the fraction of the cell its solid fills
@maths function melt!((; T, alpha, f_l, alpha_solid, melting, material)::MixtureEnthalpy)
    f_l .= liquid_fraction.(melting, T)
    alpha_solid .= phase_fraction.(melting_phase(material) == 1, alpha)*(1 - f_l)
end
# not finite: the largest, one answer for `max` on every rank
@inline relative_change(a, b) = (d = abs(a - b)/max(abs(b), one(b)); isfinite(d) ? d : typemax(d))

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
    Tf=work_field(FaceScalarField; units=SI.temperature),
    he=FieldSpec(ScalarField; units=SI.specific_energy, solved=false, predicted=false),
    rhoh=FieldSpec(ScalarField; units=SI.pressure, solved=false, output=false),
    kappaf=work_field(FaceScalarField; units=SI.conductivity), _melt_fields(m.melting)...)
_melt_fields(::Nothing) = (;)
_melt_fields(::Melting) = (f_l=FieldSpec(ScalarField; units=SI.dimensionless, solved=false, predicted=false),
    alpha_solid=FieldSpec(ScalarField; units=SI.dimensionless, solved=false, predicted=false))
dependencies(::Type{<:MixtureEnthalpy}) = (:alpha, :alphaf, :nu, :kappa, :alpha_flux, :beta_flux, :nutf)
slot(::MixtureEnthalpy) = AfterCorrection()

function setup(m::MixtureEnthalpy, state)
    (; T, Tf, rhoh, kappaf, alpha, region) = state
    (; schemes) = region.numerics
    bounded(schemes.T.divergence) && throw(ArgumentError("schemes.T: `Bounded(...)` drops T ∇⋅F, part of the energy " *
        "the phases carry: give the convection scheme alone"))
    cell() = ScalarField(region)
    on_faces() = FaceScalarField(region)
    C, T0, defect = cell(), cell(), cell()
    F, Φ, E = (on_faces(), on_faces()), (on_faces(), on_faces()), on_faces()
    stored, dalpha_dt = rate(rhoh; region, result=cell()), rate(alpha; region, result=cell())
    divF, divE = map(f -> bind!(region, div(f)), F), bind!(region, div(E))
    T_eqn = Equation(Time{Increment(region.scheme)}(C, T) + Divergence(Φ[1], T) + Divergence(Φ[2], T) - Laplacian(kappaf, T)
        == Source(defect) - Source(stored.result) - Source(divE.result); region, relaxation=nothing, old=T0, rho_old=C)
    mixture = ModelFramework.params(region.models.material)
    Pr = @field state.nu*heat_capacity(mixture, alpha, T)/state.kappa
    alphat = eddy_diffusivity(region, state.nutf, Pr, m.Pr_t)
    Tface, kappaface = bind!(region, face(T; buffer=Tf)), bind!(region, face(state.kappa, Harmonic(); buffer=kappaf))
    carried = map(Fₖ -> bind!(region, face(T, Upwind(); flux=Fₖ, buffer=Tf)), F) # T as each phase carries it
    (; T_eqn, C, T0, defect, F, Φ, E, divF, divE, stored, dalpha_dt, alphat, mixture, Tface, kappaface, carried)
end

start!(m::Bound{<:MixtureEnthalpy}) = derived!(m)
# what follows from T and α: ρh, whose old level the driver keeps, the specific enthalpy, the melt and T at the faces
function derived!(m::Bound{<:MixtureEnthalpy})
    (; he, rhoh, alpha, T, mixture) = m
    Tref = m.params.Tref
    @. rhoh = enthalpy_density(mixture, alpha, T, Tref)
    @. he = rhoh/density(mixture, alpha)
    melt_fraction!(m.params.melting, m)
    interpolate!(m.Tface)
end
melt_fraction!(::Nothing, m) = nothing
# the liquid fraction of the phase that melts, and the fraction of the cell its solid fills
function melt_fraction!(melting, m)
    (; f_l, alpha_solid, T, alpha) = m
    first = melting_phase(m.mixture) == 1
    @. f_l = liquid_fraction(melting, T)
    @. alpha_solid = phase_fraction(first, alpha)*(1 - f_l)
end

# κ between the cells and its turbulent part, of the cₚ of the phases (no eddy carries latent heat along ∇T)
function diffusivity!(m::Bound{<:MixtureEnthalpy})
    (; kappaf, alphaf, Tf, mixture, alphat) = m
    interpolate!(m.kappaface)
    eddy_diffusivity!(alphat)
    alphat.result isa ConstantScalar || @. kappaf += heat_capacity(mixture, alphaf, Tf)*alphat.result
end

# the temperature of the pass, by Newton steps in T where ρh(T) is not linear. ρh takes the change the equation gave it, so
# the energy is conserved to the tolerance of the linear solver however many steps are taken
function update!(m::Bound{<:MixtureEnthalpy})
    diffusivity!(m)
    phase_fluxes!(m)
    converged = any(1:20) do _
        linearise!(m)
        solve!(m.T_eqn)
        solved!(m)
    end
    converged || is_report_rank(mesh(m.region)) && @warn "The temperature of the two-phase energy equation is not converged after 20 Newton steps: " *
        "reduce the time step or tighten `solvers.T`" maxlog=1
    derived!(m)
end
function solved!(m::Bound{<:MixtureEnthalpy})
    (; params, T) = m
    done = temperature!(m)
    isnothing(params.T_limits) || clamp!(T.values, eltype(T.values).(params.T_limits)...)
    done
end

# the mass flux of each phase, of the volume fluxes that moved α, and its divergence
function phase_fluxes!(m)
    foreach((F, ϕ, phase) -> (@. F = phase.rho*ϕ), m.F, (m.alpha_flux, m.beta_flux), values(m.mixture.phases))
    foreach(div!, m.divF)
    ddt!(m.dalpha_dt)
end

# the equation about the current T: ρh and ∂(ρh)/∂T, the flux Σₖ Fₖ(hₖ + cₚₖ(T_f - Tₖ)) with the state Tₖ upwind of Fₖ, and the
# enthalpy at T of the mass each phase gains (a source of α, the tolerance of the pressure equation)
function linearise!(m::Bound{<:MixtureEnthalpy})
    (; T, T0, C, rhoh, defect, alpha, F, Φ, E, mixture) = m
    Tref = m.params.Tref
    a, b = values(mixture.phases)
    dα, div1, div2 = m.dalpha_dt.result, m.divF[1].result, m.divF[2].result
    @. T0 = T
    @. rhoh = enthalpy_density(mixture, alpha, T, Tref)
    @. C = apparent_capacity(mixture, alpha, T)
    @. defect = enthalpy(a, T, Tref)*(a.rho*dα + div1) + enthalpy(b, T, Tref)*(div2 - b.rho*dα)
    ddt!(m.stored)
    fill!(E.values, 0)
    foreach((phase, Fₖ, Φₖ, Tₖ) -> enthalpy_flux!(Φₖ, E, phase, Fₖ, Tₖ, m.params.Tref), (a, b), F, Φ, m.carried)
    div!(m.divE)
end
# the part Φₖ T of the enthalpy flux of a phase, and the rest, added to E
function enthalpy_flux!(Φₖ, E, phase, Fₖ, Tₖ, Tref)
    interpolate!(Tₖ)
    @. Φₖ = Fₖ*specific_heat(phase, Tₖ)
    @. E += Fₖ*(enthalpy(phase, Tₖ, Tref) - specific_heat(phase, Tₖ)*Tₖ)
end

# T of the enthalpy the equation gave the cells; whether it is the T of the equation, which ends the Newton steps
function temperature!(m::Bound{<:MixtureEnthalpy})
    (; T, T0, C, rhoh, alpha, mixture, region) = m
    is_linear(mixture) && return true
    Tref = m.params.Tref
    @. rhoh += C*(T - T0)
    @. T0 = temperature(mixture, alpha, rhoh, Tref, T0)
    change = maximum(region, @field relative_change(T, T0))
    @. T = T0
    ε = eltype(T.values)
    change <= max(ε(1e-6), 100eps(ε))
end
# not finite: the largest, one answer for `max` on every rank
@inline relative_change(a, b) = (d = abs(a - b)/max(abs(b), one(b)); isfinite(d) ? d : typemax(d))

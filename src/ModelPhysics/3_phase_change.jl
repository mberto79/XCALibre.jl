export MushyZoneDarcy, Evaporation

# NEW SECTION: the mushy zone

"""
    MushyZoneDarcy(; C)

The resistance of the solid and the mushy zone of a phase that melts (`melting=Melting(...)`), a source of `U` in a
two-phase flow: `-C α (1 - f_l)²/(f_l³ + 1e-3) U` (Voller and Prakash 1987), `α` the fraction of that phase and `f_l` its
liquid fraction. `C` (kg/(m³ s)), of the order of 1e5 to 1e8, is large enough to hold the solid still.
"""
struct MushyZoneDarcy{T} <: AbstractSource
    C::T
end
MushyZoneDarcy(; C) = MushyZoneDarcy(_float(C))
units(::Type{<:MushyZoneDarcy}) = (C=SI.density*SI.frequency,)
dependencies(::Type{<:MushyZoneDarcy}) = (f_l=:f_l, solid=:alpha_solid)
@inline function source(s::MushyZoneDarcy, cell, data, step)
    f, solid = data.f_l[cell], data.solid[cell]
    solid = max(solid, zero(solid)) # α passes its bounds by round-off
    zero(SVector{3,typeof(f)}), -oftype(f, s.C)*solid*(1 - f)/(f^3 + oftype(f, 1e-3))
end

# NEW SECTION: evaporation

const GAS_CONSTANT = 8.314462618

"""
    Evaporation(phase; T_boiling, L, molar_mass, p_boiling=101325.0, accommodation=0.82, recoil=0.54)

The evaporation of the liquid `phase` (its name in the `TwoPhaseMixture`) of a `VOF` flow with an energy equation,
given in `Physics(models=(...,))`. The surface loses `accommodation p_s √(M/(2πRT))` (kg/(m² s), Hertz–Knudsen), with the
vapour pressure `p_s = p_boiling exp(LM/R (1/T_boiling - 1/T))`. One rate `mdot_ev` (kg/(m³ s)) per outer pass feeds the
volume fraction, continuity and the energy (`-L mdot_ev`); the vapour pushes on the surface with the recoil pressure
`p_recoil = recoil p_s`. The evaporated mass joins the other phase.
"""
struct Evaporation{T,H,M,P,A} <: AbstractModel
    phase::Symbol
    T_boiling::T
    L::H
    molar_mass::M
    p_boiling::P
    accommodation::A
    recoil::A
end
Evaporation(phase::Symbol; T_boiling, L, molar_mass, p_boiling=InSI(101325.0), accommodation=0.82, recoil=0.54) =
    Evaporation(phase, map(_float, (T_boiling, L, molar_mass, p_boiling))..., promote(accommodation, recoil)...)
units(::Type{<:Evaporation}) = (T_boiling=SI.temperature, L=SI.specific_energy, molar_mass=SI.molar_mass, p_boiling=SI.pressure)
fields(::Evaporation) = (mdot_ev=FieldSpec(ScalarField; units=SI.density/SI.time, solved=false, predicted=false),
    p_recoil=FieldSpec(ScalarField; units=SI.pressure, solved=false, predicted=false),
    dalpha_ev=FieldSpec(ScalarField; units=SI.frequency, solved=false, output=false, predicted=false))
slot(::Evaporation) = BeforeFlow()
setup(e::Evaporation, state) = (; alpha0=old(state.region, state.alpha), kinetics=_kinetics(e), _exchange(e, ModelFramework.params(state.region.models.material))...)
dependencies(::Type{<:Evaporation}) = (alpha=:alpha, T=lagged(:T), grad_alpha=grad(:alpha))
_kinetics(e) = (; e.T_boiling, e.L, e.molar_mass, e.p_boiling, e.accommodation, e.recoil)
_exchange(e, material) = throw(ArgumentError("Evaporation(:$(e.phase)) needs a TwoPhaseMixture, got $(nameof(typeof(material)))"))
# whether the first phase, of fraction α, evaporates; the density of the liquid and the volume a unit of mass gains
function _exchange(e, material::TwoPhaseMixture)
    phases = material.phases
    haskey(phases, e.phase) || throw(ArgumentError("Evaporation(:$(e.phase)): the phases of the material are $(keys(phases))"))
    first = e.phase === keys(phases)[1]
    liquid, vapour = first ? values(phases) : reverse(values(phases))
    (; first, rho_liquid=liquid.rho, expansion=1/vapour.rho - 1/liquid.rho)
end

# one rate for every equation of the pass; the surface density 2x|∇x| of the liquid fraction x adds up to the area and
# vanishes with the liquid
function update!(m::Bound{<:Evaporation})
    (; mdot_ev, p_recoil, dalpha_ev, alpha, alpha0, T, grad_alpha, kinetics, first, rho_liquid, expansion) = m
    dt = m.region.clock.dt
    refresh!(grad_alpha)
    foreach_cell(mdot_ev) do i
        x, x⁰ = phase_fraction(first, alpha[i]), phase_fraction(first, alpha0[i])
        pₛ = vapour_pressure(kinetics, T[i])
        ṁ = 2x*norm(grad_alpha[i])*evaporation_flux(kinetics, T[i], pₛ)
        ṁ = clamp(ṁ, zero(ṁ), max(oftype(ṁ, rho_liquid)*x⁰/oftype(ṁ, dt), zero(ṁ)))
        p_recoil[i] = oftype(pₛ, kinetics.recoil)*pₛ
        # ∂x/∂t; the volume flux still holds the expansion of the rate before, which the equation of α takes as x∇⋅ϕ
        dx = -ṁ/oftype(ṁ, rho_liquid) - x⁰*mdot_ev[i]*oftype(ṁ, expansion)
        dalpha_ev[i] = first ? dx : -dx
        mdot_ev[i] = ṁ
    end
end
function sources(e::Evaporation, physics)
    flow = ModelFramework.params(physics.flow)
    flow isa VOF || throw(ArgumentError("Evaporation needs the flow VOF, which holds a surface, got $(nameof(typeof(flow)))"))
    (; first, expansion) = _exchange(e, ModelFramework.params(physics.material))
    (alpha=ProportionalTo(:dalpha_ev), continuity=ProportionalTo(:mdot_ev, expansion), T=ProportionalTo(:mdot_ev, -e.L),
        interface_pressure=ProportionalTo(:p_recoil, first ? 1.0 : -1.0))
end

@inline vapour_pressure(e, T) = oftype(T, e.p_boiling)*exp(oftype(T, e.L*e.molar_mass/GAS_CONSTANT)*(1/oftype(T, e.T_boiling) - 1/T))
@inline evaporation_flux(e, T, pₛ) = oftype(T, e.accommodation)*pₛ*sqrt(oftype(T, e.molar_mass/(2π*GAS_CONSTANT))/T)

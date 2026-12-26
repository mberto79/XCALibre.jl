_eos_wrapper(fluid::Union{H2,H2_para}, T, P) = EOS_wrapper_H2(fluid, T, P)
_eos_wrapper(fluid::N2, T, P) = EOS_wrapper_N2(fluid, T, P)

_mu_high_fidelity(fluid::Union{H2,H2_para}, T, rho) = mu_high_fidelity_H2(T, rho)
_mu_high_fidelity(fluid::N2, T, rho) = mu_high_fidelity_N2(T, rho)

_thermal_conductivity(fluid::Union{H2,H2_para}, args...) = thermal_conductivity_H2(fluid, args...)
_thermal_conductivity(fluid::N2, args...) = thermal_conductivity_N2(args...)

"""
    HelmholtzEnergy(name=N2())(T, p)

The properties of a real fluid (`N2()`, `H2()` or `H2_para()`) at `T` and `p`, in SI units: `rho`, `cv`, `cp`, `u`, `h`, `s`,
`beta`, `mu` and `k`, each of the liquid and of the vapour (the phase that is not stable is that of saturation at `p`; both are
the same above the critical temperature), and `sigma`, `L_vap` and `T_sat`.
"""
function (eos::HelmholtzEnergy)(T, p)
    # specific energies in kJ, which the conductivity takes
    rho, cv, cp, kT, kT_ref, u, h, s, beta, L_vap, T_sat = _eos_wrapper(eos.name, T, p)
    mu = _mu_high_fidelity.(Ref(eos.name), T, rho) # μPa s
    k = _thermal_conductivity.(Ref(eos.name), rho, T, cp, cv, kT, kT_ref, mu)
    (; rho, cv=1000cv, cp=1000cp, u=1000u, h=1000h, s=1000s, beta, mu=1e-6mu, k, sigma=calculate_surface_tension(eos.name, T),
        L_vap=1000L_vap, T_sat)
end

"""
    TwoPhaseMixture(fluid; p)

The `liquid` and `vapour` of a real fluid (`N2()`, `H2()` or `H2_para()`) at saturation at the pressure `p` (Pa), with their
surface tension. `HelmholtzEnergy(name=fluid)(T, p)` gives the boiling temperature `T_sat` and the latent heat `L_vap` that
`Evaporation` takes.

# Example
    material = TwoPhaseMixture(N2(); p=101325.0)
"""
function TwoPhaseMixture(fluid::HelmholtzEnergyFluid; p)
    eos = HelmholtzEnergy(name=fluid)
    (; T_sat) = eos(0.98*get_surface_tension_properties(fluid).T_c, p)
    T_sat > 0 || throw(ArgumentError("TwoPhaseMixture($(nameof(typeof(fluid)))()): no saturation at p = $p Pa"))
    (; rho, mu, cp, k, sigma) = eos(T_sat, p)
    liquid, vapour = map(i -> Newtonian(; rho=rho[i], mu=mu[i], cp=cp[i], kappa=k[i]), (1, 2))
    TwoPhaseMixture(; sigma, liquid, vapour)
end

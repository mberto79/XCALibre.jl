_mu_high_fidelity(fluid::Union{H2,H2_para}, T, rho) = mu_high_fidelity_H2(T, rho)
_mu_high_fidelity(fluid::N2, T, rho) = mu_high_fidelity_N2(T, rho)

_thermal_conductivity(fluid::Union{H2,H2_para}, args...) = thermal_conductivity_H2(fluid, args...)
_thermal_conductivity(fluid::N2, args...) = thermal_conductivity_N2(args...)

"""
    HelmholtzEnergy(name=N2())(T, p)

The properties of a real fluid (`N2()`, `H2()` or `H2_para()`) at `T` and `p`, in SI units: `rho`, `cv`, `cp`, `u`, `h`, `s`,
`beta`, `mu` and `k`, each of the liquid and of the vapour, and `sigma`, `L_vap` and `T_sat`, in the precision of `T` and `p`. The phase
that is not stable is that of saturation at `p`, and `L_vap` the latent heat there. Above the critical temperature or pressure, or below the
pressure of the triple point, both are the same and `L_vap` and `T_sat` are zero.
"""
function (eos::HelmholtzEnergy)(T, p)
    F = float(promote_type(typeof(T), typeof(p)))
    # the pressure of a liquid is a small difference of large terms: at least double precision
    T, p = convert.(promote_type(F, Float64), (T, p))
    phases, L_vap, T_sat = EOS_wrapper(eos.name, T, p, helmholtz_constants(eos.name, typeof(T)))
    of(f) = F[f(s) for s ∈ phases]
    viscosity(s) = 1e-6*_mu_high_fidelity(eos.name, s.T, s.rho)
    # specific energies in kJ from the equation of state
    (; rho=of(s -> s.rho), cv=of(s -> 1000s.cv), cp=of(s -> 1000s.cp), u=of(s -> 1000s.u), h=of(s -> 1000s.h), s=of(s -> 1000s.s), beta=of(s -> s.beta),
        mu=of(viscosity), k=of(s -> _thermal_conductivity(eos.name, s.rho, s.T, 1000s.cp, 1000s.cv, s.kT, s.kT_ref, viscosity(s))),
        sigma=F(calculate_surface_tension(eos.name, T)), L_vap=F(1000L_vap), T_sat=F(T_sat))
end

"""
    TwoPhaseMixture(fluid; p, sigma)

The `liquid` and `vapour` of a real fluid (`N2()`, `H2()` or `H2_para()`) at saturation at the pressure `p` (Pa), with their
surface tension unless `sigma` is given (0 for a `DriftFlux` flow). `HelmholtzEnergy(name=fluid)(T, p)` gives the boiling temperature `T_sat` and the latent heat `L_vap` that
`Evaporation` takes.

# Example
    material = TwoPhaseMixture(N2(); p=101325.0)
"""
function TwoPhaseMixture(fluid::HelmholtzEnergyFluid; p, sigma=nothing)
    eos = HelmholtzEnergy(name=fluid)
    (; T_c, p_triple, p_c) = helmholtz_constants(fluid, Float64)
    p_triple < p < p_c || throw(ArgumentError("TwoPhaseMixture($(nameof(typeof(fluid)))()): no saturation at p = $p Pa, " *
        "outside the pressures of its triple and critical points, $p_triple and $p_c Pa"))
    (; T_sat) = eos(0.98T_c, p)
    s = eos(T_sat, p)
    liquid, vapour = map(i -> Newtonian(; rho=s.rho[i], mu=s.mu[i], cp=s.cp[i], kappa=s.k[i]), (1, 2))
    TwoPhaseMixture(; tracked=:liquid, sigma=something(sigma, s.sigma), liquid, vapour)
end

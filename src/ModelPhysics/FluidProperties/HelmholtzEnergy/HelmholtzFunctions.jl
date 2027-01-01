
"""
Stores all fluid-specific constants required for the Helmholtz Equation of State,
ancillary equations, and associated property calculations.
"""
struct HelmholtzFluidConstants{T<:Real,V<:AbstractVector}
    T_c::T
    rho_c::T
    R_univ::T
    M::T
    T_ref::T
    a_coeffs::V
    k_coeffs::V
    N::V
    t::V
    d::V
    p::V
    α::V
    β::V
    γ::V
    D::V
    p_c::T
    vapour_N::V
    vapour_k::V
    T_triple::T
    p_triple::T
    liquid_multiplier::T
end
Adapt.@adapt_structure HelmholtzFluidConstants


### Lambdas - functions that are useful for quick calculations of various properties


function lambda_0_10(δ::F, τ::F, constants, fluid) where F <:Real
    return τ * d_alpha_0_d_tau(δ, τ, constants, fluid)
end
function lambda_0_20(δ::F, τ::F, constants, fluid) where F <:Real
    return (τ^2) * d2_alpha_0_d_tau2(δ, τ, constants, fluid)
end


function lambda_r_01(δ::F, τ::F, constants, fluid) where F <:Real
    return δ * d_alpha_r_d_delta(δ, τ, constants, fluid)
end
function lambda_r_02(δ::F, τ::F, constants, fluid) where F <:Real
    return (δ^2) * d2_alpha_r_d_delta2(δ, τ, constants, fluid)
end

function lambda_r_10(δ::F, τ::F, constants, fluid) where F <:Real
    return τ * d_alpha_r_d_tau(δ, τ, constants, fluid)
end
function lambda_r_20(δ::F, τ::F, constants, fluid) where F <:Real
    return (τ^2) * d2_alpha_r_d_tau2(δ, τ, constants, fluid)
end

function lambda_r_11(δ::F, τ::F, constants, fluid) where F <:Real
    return δ * τ * d2_alpha_r_d_delta_d_tau(δ, τ, constants, fluid)
end


function lambda_total_10(δ::F, τ::F, constants, fluid) where F <:Real
    return lambda_0_10(δ, τ, constants, fluid) + lambda_r_10(δ, τ, constants, fluid)
end
function lambda_total_20(δ::F, τ::F, constants, fluid) where F <:Real
    return lambda_0_20(δ, τ, constants, fluid) + lambda_r_20(δ, τ, constants, fluid)
end


### CORE CALCULATIONS SECTION

"""Computes pressure (in Pa) for a given temperature (K) and molar density (mol/m^3)."""
function compute_pressure(T::F, rho::F, constants, fluid) where F <:Real
    (; T_c, rho_c, R_univ) = constants
    τ = T_c / T
    δ = rho / rho_c
    
    Z = F(1) + lambda_r_01(δ, τ, constants, fluid)
    return Z * rho * R_univ * T
end

"""Computes the isochoric (constant volume) heat capacity in J/(mol*K)."""
function c_v(δ::F, τ::F, constants, fluid) where F <:Real
    (; R_univ) = constants
    return -R_univ * lambda_total_20(δ, τ, constants, fluid)
end

"""Computes the isobaric (constant pressure) heat capacity in J/(mol*K)."""
function c_p(δ::F, τ::F, constants, fluid) where F <:Real
    (; R_univ) = constants
    cv_term = c_v(δ, τ, constants, fluid)
    numerator = (one(F) + lambda_r_01(δ, τ, constants, fluid) - lambda_r_11(δ, τ, constants, fluid))^2
    denominator = one(F) + F(2) * lambda_r_01(δ, τ, constants, fluid) + lambda_r_02(δ, τ, constants, fluid)
    return cv_term + (R_univ * (numerator / denominator))
end

"""Computes the isothermal compressibility in 1/Pa (required for thermal conductivity computation)."""
function k_T(T::F, rho::F, constants, fluid) where F <:Real
    (; T_c, rho_c, R_univ) = constants
    τ = T_c / T
    δ = rho / rho_c
    term1 = rho * R_univ * T
    term2 = one(F) + F(2) * lambda_r_01(δ, τ, constants, fluid) + lambda_r_02(δ, τ, constants, fluid)
    return one(F) / (term1 * term2)
end

"""Computes the ideal-gas internal energy (u0) in J/mol at a given temperature."""
function u0_calc(T::F, constants, fluid) where F <:Real
    (; T_c, R_univ) = constants
    τ = T_c / T
    return R_univ * T * lambda_0_10(one(F), τ, constants, fluid)
end

"""Computes the ideal-gas enthalpy (h0) in J/mol at a given temperature."""
function h0_calc(T::F, constants, fluid) where F <:Real
    (; R_univ) = constants
    return u0_calc(T, constants, fluid) + R_univ * T
end

"""Computes the total internal energy (ideal + residual) in J/mol."""
function internal_energy_calc(T::F, δ::F, τ::F, constants, fluid) where F <:Real
    (; R_univ) = constants
    u_ideal = u0_calc(T, constants, fluid)
    u_residual = R_univ * T * lambda_r_10(δ, τ, constants, fluid)
    return u_ideal + u_residual
end

"""Computes the total enthalpy (ideal + residual) in J/mol."""
function enthalpy_calc(T::F, δ::F, τ::F, constants, fluid) where F <:Real
    (; R_univ) = constants
    h_ideal = h0_calc(T, constants, fluid)
    h_residual = R_univ * T * (lambda_r_10(δ, τ, constants, fluid) + lambda_r_01(δ, τ, constants, fluid))
    return h_ideal + h_residual
end

"""Computes the total entropy (ideal + residual) in J/(mol*K)."""
function entropy_calc(δ::F, τ::F, constants, fluid) where F <:Real
    (; R_univ) = constants
    term1 = lambda_total_10(δ, τ, constants, fluid)
    term2 = alpha_0(δ, τ, constants, fluid) + alpha_r(δ, τ, constants, fluid)
    return R_univ * (term1 - term2)
end

"""Computes the isobaric expansion coefficient in 1/K."""
function beta_calc(T::F, δ::F, τ::F, constants, fluid) where F <:Real
    numerator = one(F) + lambda_r_01(δ, τ, constants, fluid) - lambda_r_11(δ, τ, constants, fluid)
    denominator = one(F) + F(2)*lambda_r_01(δ, τ, constants, fluid) + lambda_r_02(δ, τ, constants, fluid)
    
    return (one(F) / T) * (numerator / denominator)
end


# Advanced function that accounts for discontinuities
"""
Iteratively solves for molar density (mol/m3) given a temperature (K) and pressure (Pa).
Uses the Newton-Raphson method with an initial guess `rho_guess`.
"""
function find_density_advanced(T::F, P_target::F, rho_guess::F, constants, fluid;
    max_iter=100, tol=1.0e-8) where F <:Real

    (; T_c, p_c, rho_c, R_univ) = constants
    TOL = 1e-4

    if (abs(T - T_c) < TOL) && (abs(P_target - p_c) < TOL)
        return rho_c # Exception case, return critical density straight away (at T=T_crit and p=p_crit)
    end

    τ = T_c / T
    RT = R_univ * T

    # Initial guess for density
    rho = rho_guess

    for it in 1:max_iter
        δ = rho / rho_c
        
        p_calc = compute_pressure(T, rho, constants, fluid)
        f = p_calc - P_target

        if abs(f / P_target) < tol
            return rho
        end

        # Analytical derivative dp/drho
        dp_drho = RT * (one(F) + F(2) * lambda_r_01(δ, τ, constants, fluid) + lambda_r_02(δ, τ, constants, fluid))
        
        # Newton-Raphson step
        step = f / dp_drho
        relaxation_coeff = one(F)
        rho_new = rho - ( relaxation_coeff * step )
        
        # Check for nonphysical results
        if rho_new <= 0 || !isfinite(rho_new)

            error("[Density Solver] Nonphysical density value was obtained")
        end
        rho = rho_new
    end

    error("[Density Solver] Did not converge in $max_iter iterations! T: $T, p: $P_target")
end


"""Calculates the saturation pressure (in Pa) for a given temperature using a simplified ancillary equation."""
function vapour_pressure_ancillary(T::F, constants, fluid) where F <:Real
    (; T_c, p_c, vapour_N, vapour_k) = constants

    # Coefficients and exponents from Table 8
    N = vapour_N
    k = vapour_k
    
    θ = one(F) - T / T_c
    
    sum_val = zero(F)
    for i in eachindex(N)
        sum_val += N[i] * (θ^k[i])
    end
    
    ln_pr = (T_c / T) * sum_val
    
    return exp(ln_pr) * p_c
end

"""Calculates the derivative of saturation pressure with respect to temperature (dPsat/dT) using the ancillary equation."""
function dPsat_dT(T::F, p_pair::F, constants, fluid) where F <:Real
    (; T_c, vapour_N, vapour_k) = constants
    
    # Coefficients and exponents from Table 8
    N = vapour_N
    k = vapour_k
    
    θ = one(F) - T / T_c
    
    S_T = zero(F)
    sum_dS_dT_term = zero(F)
    for i in eachindex(N)
        S_T += N[i] * (θ^k[i])
        sum_dS_dT_term += N[i] * k[i] * (θ^(k[i] - one(F)))
    end

    derivative_term = ( (-T_c / (T^2)) * S_T ) - ( (one(F) / T) * sum_dS_dT_term )
    
    return p_pair * derivative_term # apply chain rule
end


"""Iteratively solves for the saturation temperature (in K) for a given pressure (Pa) using the ancillary equation."""
function find_saturation_temperature(P_target::F, constants, fluid; max_iter=100, tol=1.0e-7) where F <:Real
    (; T_c, p_c, T_triple, p_triple, vapour_N) = constants
    # Newton-Raphson method, similar to density

    if P_target >= p_c # Check if there is such thing as saturation temperature
        return zero(F)
    end
    if P_target < p_triple
        return zero(F)
    end

    # Initial guess for temp using a simplified inversion of the ancillary equation
    N1 = vapour_N[1] # First coefficient from the ancillary equation
    T_guess = T_c / (one(F) + log(P_target / p_c) / N1)
    
    T = clamp(T_guess, T_triple, T_c - 1e-6) # Make sure guess is physical
   
    for it in 1:max_iter
        # Calculate residual
        P_calc = vapour_pressure_ancillary(T, constants, fluid)
        f = P_calc - P_target

        # Check for convergence
        if abs(f / P_target) < tol
            return T
        end

        # Calculate derivative for Newton-Raphson step
        dP_dT = dPsat_dT(T, P_calc, constants, fluid)
        
        if abs(dP_dT) < 1e-9 # Avoid division by zero
             error("T_SAT : DERIVATIVE IS ALMOST ZERO")
        end

        # Newton-Raphson step
        T_new = T - f / dP_dT
        
        T = clamp(T_new, T_triple, T_c - 1e-6)
    end
    
    if abs(T - T_c) < F(1e-4)
        return T_c # exception case where p=p_crit and T=t_crit
    else
        error("[T_saturation Solver] Did not converge in $max_iter iterations. TEMP: $T")
    end
end


"""
Computes a set of key thermodynamic properties from molar density and temperature,
and converts them from molar to mass-specific units.
"""
function params_computation(rho_mol::F, T::F, constants, fluid) where F <:Real
    (; T_c, rho_c, M, T_ref) = constants

    τ = T_c / T
    δ = rho_mol / rho_c

    cv_mol = c_v(δ, τ, constants, fluid)
    cp_mol = c_p(δ, τ, constants, fluid)
    kT = k_T(T, rho_mol, constants, fluid)
    kT_ref = k_T(T_ref, rho_mol, constants, fluid)

    internal_energy_mol = internal_energy_calc(T, δ, τ, constants, fluid)
    enthalpy_mol = enthalpy_calc(T, δ, τ, constants, fluid)
    entropy_mol = entropy_calc(δ, τ, constants, fluid)
    
    beta = beta_calc(T, δ, τ, constants, fluid)

    conversion_factor = one(F) / (M * F(1e3))

    rho = rho_mol * M

    cv = cv_mol*conversion_factor
    cp = cp_mol*conversion_factor
    internal_energy = internal_energy_mol*conversion_factor
    enthalpy = enthalpy_mol*conversion_factor
    entropy = entropy_mol*conversion_factor

    return rho, cv, cp, kT, kT_ref, internal_energy, enthalpy, entropy, beta
end


"""
The properties of the liquid and of the vapour at `T` and `p`, the phase that is not stable at the saturation temperature of `p`, and the latent
heat of evaporation at `p`. Where `p` has no saturation, or above the critical temperature, both are the one phase there is, `L_vap` and `T_sat` zero.
"""
function EOS_wrapper(fluid::HelmholtzEnergyFluid, T::F, p::F, constants) where F <:Real
    (; T_c, rho_c, R_univ, p_c, liquid_multiplier) = constants

    function state(T, rho_guess)
        rho, cv, cp, kT, kT_ref, u, h, s, beta = params_computation(find_density_advanced(T, p, rho_guess, constants, fluid), T, constants, fluid)
        (; T, rho, cv, cp, kT, kT_ref, u, h, s, beta)
    end
    liquid(T) = state(T, liquid_multiplier*rho_c)
    vapour(T) = state(T, p/(R_univ*T)) # from the ideal gas

    T_sat = T < T_c ? find_saturation_temperature(p, constants, fluid) : zero(F)
    if iszero(T_sat)
        one_phase = T < T_c && p >= p_c ? liquid(T) : vapour(T)
        return (one_phase, one_phase), zero(F), T_sat
    end
    saturated = liquid(T_sat), vapour(T_sat)
    phases = T < T_sat ? (liquid(T), saturated[2]) : (saturated[1], vapour(T))
    phases, saturated[2].h - saturated[1].h, T_sat
end

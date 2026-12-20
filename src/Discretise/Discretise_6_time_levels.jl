# NEW SECTION: midpoint schemes, solved at tⁿ⁺ᵅᶠ and advanced to tⁿ⁺¹ by the driver at the end of the step

const AlphaScheme = Union{CrankNicolson,GeneralizedAlpha}

# (α_m, α_f, γ): α_m = (3 - ρ∞)/(2(1 + ρ∞)), α_f = 1/(1 + ρ∞), γ = 1/2 + α_m - α_f
alphas(::CrankNicolson, T) = (T(1)/2, T(1)/2, T(1)/2)
function alphas(s::GeneralizedAlpha, T)
    ρ = T(s.rho_inf)
    αm, αf = (3 - ρ)/(2(1 + ρ)), 1/(1 + ρ)
    (αm, αf, T(1)/2 + αm - αf)
end
# those of the step; every unknown is at tⁿ⁺¹ under the other schemes and on the backward-Euler first step of a run
@inline step_alphas(s, step) = (o = one(step.dt); (o, o, o))
@inline step_alphas(s::AlphaScheme, step) = step.history < 2 ? (o = one(step.dt); (o, o, o)) : alphas(s, typeof(step.dt))

keeps_rate(::GeneralizedAlpha) = true
history_levels(::AlphaScheme) = 3 # φⁿ and two steps before it (the constraint written at tⁿ⁺¹ reads α_f of the last)

# ∂ρφ/∂t at tⁿ⁺ᵅᵐ = c(ρφ - ρφⁿ)/Δt + (1 - α_m/γ)·rateⁿ, c = α_m/(α_f γ); Crank-Nicolson: c = 2, no rate
@inline function ddt_weights(s::AlphaScheme, step)
    αm, αf, γ = step_alphas(s, step)
    c = αm/(αf*γ)
    (c, (c,))
end
@inline ddt_source(s::CrankNicolson, ρφ_olds, rate_old, vol, step) =
    first(ddt_weights(s, step))*(ρφ_olds[1]*(old_volume(vol, 1)/step.dt))
@inline ddt_source(s::GeneralizedAlpha, ρφ_olds, rate_old, vol, step) =
    first(ddt_weights(s, step))*(ρφ_olds[1]*(old_volume(vol, 1)/step.dt)) - rate_part(s, rate_old, step)*old_volume(vol, 1)
@inline rate_part(s::GeneralizedAlpha, rate_old, step) = ((αm, _, γ) = step_alphas(s, step); (1 - αm/γ)*rate_old)

# rateⁿ⁺¹ = (ρφ - ρφⁿ)/(α_f γ Δt) + (1 - 1/γ)·rateⁿ, from the solution ρφ at tⁿ⁺ᵅᶠ
@inline function next_rate(s::AlphaScheme, ρφ, ρφ_old, rate_old, step)
    αm, αf, γ = step_alphas(s, step)
    (ρφ - ρφ_old)/(αf*γ*step.dt) + (1 - 1/γ)*rate_old
end

# the one level is φ⁰, weighted as φ
@inline ddt_weights(s::Increment, step) = (a0 = first(ddt_weights(s.scheme, step)); (a0, (a0,)))
@inline ddt_source(s::Increment, ρφ_olds, rate_old, vol, step) = first(ddt_weights(s, step))*(ρφ_olds[1]*(old_volume(vol, 1)/step.dt))

# xⁿ⁺¹ = xⁿ + (xⁿ⁺ᵅᶠ - xⁿ)/α_f; a rate evaluated at tⁿ⁺ᵅᵐ, rateⁿ⁺¹ = rateⁿ + (rateⁿ⁺ᵅᵐ - rateⁿ)/α_m
@inline advance(x, x0, α) = x0 + (x - x0)/α

# the valid levels a scheme keeps: old levels and, for a scheme that keeps one, the rate
history_levels(scheme) = previous_levels(scheme) + keeps_rate(scheme)

function check_clock(term, clock)
    isnothing(term) || ddt_scheme(term.type) isa SteadyState || !iszero(clock.dt) || throw(ArgumentError(
        "a $(nameof(typeof(ddt_scheme(term.type)))) Time term needs the clock of the step (its dt is zero): bind the " *
        "equation with `region=` or `clock=`"))
    nothing
end

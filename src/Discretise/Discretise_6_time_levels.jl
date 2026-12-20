# NEW SECTION: Crank-Nicolson in trapezoidal form, ddtⁿ⁺¹ = (1 + c)(ρφⁿ⁺¹ - ρφⁿ)/Δt - c ddtⁿ

# c of the step: 1 once the rate of the step before is valid (the clock's history counts it), 0 on the
# backward-Euler first step
@inline cn_coefficient(step) = step.history >= 2
keeps_rate(::CrankNicolson) = true
@inline ddt_diagonal(::CrankNicolson, ρ, vol, step) = (1 + cn_coefficient(step))*ρ*new_volume(vol)/step.dt
@inline function ddt_source(::CrankNicolson, ρφ_olds, rate_old, vol, step)
    c = cn_coefficient(step)
    ((1 + c)*ρφ_olds[1]/step.dt + c*rate_old)*old_volume(vol, 1)
end
# the rate at the end of the step the source was made for, from ρφ there and ρφⁿ
@inline next_rate(::CrankNicolson, ρφ, ρφ_old, rate_old, step) =
    (c = cn_coefficient(step); (1 + c)*(ρφ - ρφ_old)/step.dt - c*rate_old)

# the valid levels a scheme keeps: old levels and, for a scheme that keeps one, the rate
history_levels(scheme) = previous_levels(scheme) + keeps_rate(scheme)

function check_clock(term, clock)
    isnothing(term) || ddt_scheme(term.type) isa SteadyState || !iszero(clock.dt) || throw(ArgumentError(
        "a $(nameof(typeof(ddt_scheme(term.type)))) Time term needs the clock of the step (its dt is zero): bind the " *
        "equation with `region=` or `clock=`"))
    nothing
end

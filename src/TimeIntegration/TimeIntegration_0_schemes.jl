export TimeScheme, SteadyState, Euler, CrankNicolson, GeneralizedAlpha, BDF2, MultistageScheme, TRBDF2, ESDIRK3, ESDIRK4
export ddt_diagonal, ddt_source, keeps_rate, new_volume, old_volume

# NEW SECTION: time schemes

abstract type TimeScheme end
struct SteadyState <: TimeScheme end
struct Euler <: TimeScheme end
"""
    CrankNicolson()

Crank-Nicolson time scheme in midpoint form, second order and undamped: every unknown and term of an equation is
solved at tⁿ⁺¹ᐟ² (boundary values and sources too), and the step ends by advancing each field to
xⁿ⁺¹ = 2xⁿ⁺¹ᐟ² - xⁿ. For a linear problem this is the trapezoidal rule. It is `GeneralizedAlpha(1)` without the
rate; the first time step of a run is a backward-Euler step. `GeneralizedAlpha(ρ∞ < 1)` and `BDF2()` damp the
stiff modes it leaves undamped. With `PISO` keep the Courant number below 2 or take 3 outer passes.
"""
struct CrankNicolson <: TimeScheme end

"""
    GeneralizedAlpha(ρ∞)

Generalized-α time scheme (Jansen, Whiting and Hulbert), second order: every unknown and term of an equation is
solved at tⁿ⁺ᵅᶠ, and the step ends by advancing each field to xⁿ⁺¹ = xⁿ + (xⁿ⁺ᵅᶠ - xⁿ)/α_f, and its rate. ρ∞ in
[0, 1] damps the highest frequencies by the factor ρ∞ per step: 1 is `CrankNicolson()`, 0 damps them in one step;
0.4 to 0.7 suits LES and DNS. It keeps the rate of each unknown; the first time step of a run is a backward-Euler
step.
"""
struct GeneralizedAlpha <: TimeScheme
    rho_inf::Float64
    GeneralizedAlpha(ρ::Real) = 0 <= ρ <= 1 ? new(ρ) : throw(ArgumentError("GeneralizedAlpha(ρ∞): ρ∞ = $ρ is not in [0, 1]"))
end

"""
    BDF2()

Second-order backward differentiation, with every term of the equation at tⁿ⁺¹: the Time term is
((1 + 2r)/(1 + r) xⁿ⁺¹ - (1 + r) xⁿ + r²/(1 + r) xⁿ⁻¹)/Δtⁿ with r = Δtⁿ/Δtⁿ⁻¹. A- and L-stable, it damps
the stiff modes (acoustics at low Mach, impulsive starts) that Crank-Nicolson leaves undamped. It keeps
two old levels and no rate; the first time step of a run is a backward-Euler step.
"""
struct BDF2 <: TimeScheme end

"""
    MultistageScheme

A time scheme of several implicit stages per step (ESDIRK): the driver repeats the outer passes at the time of each
stage, so every equation, condition and model takes its stage values, and the last stage is the solution at tⁿ⁺¹.
`TRBDF2()`, `ESDIRK3()`, `ESDIRK4()`; one of your own is a subtype with `tableau(scheme)`, `starting_tableau(scheme)`
and `stage_diagonal(scheme)`.
"""
abstract type MultistageScheme <: TimeScheme end

"""
    TRBDF2()

The trapezoidal rule to tⁿ + (2 - √2)Δt, then BDF2 to tⁿ⁺¹ (Bank et al.; Hosea and Shampine): two implicit stages with
one diagonal, second order, L-stable. Its third-order companion estimates the error of the step, which
`Adaptive(tolerance=...)` keeps within a tolerance.
"""
struct TRBDF2 <: MultistageScheme end

"""
    ESDIRK3()
    ESDIRK4()

The implicit schemes ARK3(2)4L[2]SA and ARK4(3)6L[2]SA of Kennedy and Carpenter: three and five implicit stages with one
diagonal, third and fourth order, L-stable, each with an estimate of the error of the step (`Adaptive(tolerance=...)`).
Coefficients an equation lags converge by one order per outer pass: `Transient(ESDIRK3(); dt, outer_loops=2)` for third order in a
nonlinear flow, 3 for fourth. The pressure of an incompressible flow falls to second order where a boundary velocity varies
in time.
"""
struct ESDIRK3 <: MultistageScheme end
@doc (@doc ESDIRK3)
struct ESDIRK4 <: MultistageScheme end

# a₀ρ(φ - φ⁰)/Δt about a level φ⁰ of the step: the implicit part of a quantity linearised in φ
struct Increment{S<:TimeScheme} <: TimeScheme
    scheme::S
end

# xⁿ⁺¹ ≈ xⁿ + (Δtⁿ/Δtⁿ⁻¹)(xⁿ - xⁿ⁻¹)
struct LinearExtrapolation end
@inline extrapolate(::LinearExtrapolation, x, x0, r) = x + r*(x - x0)
@inline extrapolate(::Nothing, x, x0, r) = x

# what the driver keeps for a time scheme: the predictor of explicitly read fields and the number of old levels
predictor(scheme) = nothing
# the schemes above first order: the explicitly read fields are predicted
const PredictedScheme = Union{CrankNicolson,GeneralizedAlpha,BDF2,MultistageScheme}
predictor(::PredictedScheme) = LinearExtrapolation()
previous_levels(scheme) = 1
previous_levels(::SteadyState) = 0
previous_levels(::BDF2) = 2

# NEW SECTION: time scheme contract

@doc raw"""
    ddt_diagonal(scheme::TimeScheme, ρ, vol, step::StepData)

The diagonal coefficient of the `Time` term in the row of a cell, required for every time scheme,
from its `ρ` at the new level, its volume levels `vol` (read with `new_volume(vol)` and
`old_volume(vol, k)`; one value on a fixed mesh) and the step data `step` (`dt`, `dt_prev`, `history`).
"""
function ddt_diagonal end

@doc raw"""
    ddt_source(scheme::TimeScheme, ρφ_olds, rate_old, vol, step::StepData)

The right-hand side of the `Time` term in the row of a cell, required for every time scheme, from
the tuple of its previous levels `ρφ_olds = (ρⁿφⁿ, ρⁿ⁻¹φⁿ⁻¹, ...)`, `previous_levels(scheme)` long,
and the rate of the step before (`rate_old`, read only by a scheme that `keeps_rate`). Values are
numbers for a scalar unknown and `SVector`s for a vector one.
"""
function ddt_source end

"""
    keeps_rate(scheme::TimeScheme)

`true` when the scheme keeps the rate of the step before: its source is filled once per step and
the assembly reads it (default `false`).
"""
keeps_rate(scheme) = false

contract(::Type{<:TimeScheme}) = (required=(ddt_diagonal, ddt_source), optional=(keeps_rate, previous_levels))

# the cell volume at the new level and k levels back; a fixed mesh keeps one
@inline new_volume(vol::Number) = vol
@inline old_volume(vol::Number, k) = vol

@inline ddt_diagonal(::SteadyState, ρ, vol, step) = zero(new_volume(vol))
@inline ddt_source(::SteadyState, ρφ_olds, rate_old, vol, step) = zero(new_volume(vol))

@inline ddt_diagonal(::Euler, ρ, vol, step) = ρ*(new_volume(vol)/step.dt)
@inline ddt_source(::Euler, ρφ_olds, rate_old, vol, step) = ρφ_olds[1]*(old_volume(vol, 1)/step.dt)

# ∂ρφ/∂t = (a₀ρφⁿ⁺¹ - Σₖ aₖρφₖ)/Δt for a scheme without a rate: the rates (ddt!) combine old levels with these weights
@inline ddt_weights(::Euler, step) = (1, (1,))
@inline function ddt_weights(::BDF2, step)
    T = typeof(step.dt)
    step.history < 2 && return (one(T), (one(T), zero(T))) # first step of a run: backward Euler
    r = step.dt/step.dt_prev
    ((1 + 2r)/(1 + r), (1 + r, -r^2/(1 + r)))
end

# Σₖ aₖxₖ, and its elementwise form over arrays of the levels
@inline old_sum(a::Tuple{Any}, x::Tuple{Any}) = a[1]*x[1]
@inline old_sum(a::Tuple, x::Tuple) = a[1]*x[1] + old_sum(Base.tail(a), Base.tail(x))
struct OldSum{A}
    a::A
end
@inline (s::OldSum)(x...) = old_sum(s.a, x)

# the schemes with weights; grouped as Euler's, so the backward-Euler first step is Euler's to the bit
@inline ddt_diagonal(s::Union{PredictedScheme,Increment}, ρ, vol, step) = first(ddt_weights(s, step))*ρ*(new_volume(vol)/step.dt)
@inline ddt_source(s::BDF2, ρφ_olds, rate_old, vol, step) = old_sum(last(ddt_weights(s, step)),
    (ρφ_olds[1]*(old_volume(vol, 1)/step.dt), ρφ_olds[2]*(old_volume(vol, 2)/step.dt)))

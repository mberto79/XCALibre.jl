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
# the one old level weighted as the new
@inline ddt_source(s::Union{CrankNicolson,Increment}, ρφ_olds, rate_old, vol, step) =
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

# xⁿ⁺¹ = xⁿ + (xⁿ⁺ᵅᶠ - xⁿ)/α_f; a rate evaluated at tⁿ⁺ᵅᵐ, rateⁿ⁺¹ = rateⁿ + (rateⁿ⁺ᵅᵐ - rateⁿ)/α_m
@inline advance(x, x0, α) = x0 + (x - x0)/α

# NEW SECTION: multi-stage implicit schemes

"""
    Tableau(a, c, e, order)

The coefficients of a `MultistageScheme` with M implicit stages: stage k is at tⁿ + c[k]Δt, where
ρφ = (ρφ)ⁿ + Δt(Σⱼ a[k][j]Fⱼ + γF), F₁ the rate at tⁿ, Fⱼ₊₁ that of stage j and γ = `stage_diagonal(scheme)`; the last
stage is at tⁿ⁺¹. `e`, M + 1 weights, gives the error of the step, Δt Σⱼ eⱼFⱼ, of size O(Δt^order); zeros for no estimate.
"""
struct Tableau{M,N}
    a::NTuple{M,NTuple{M,Float64}}
    c::NTuple{M,Float64}
    e::NTuple{N,Float64}
    order::Int
    function Tableau(a::NTuple{M,Tuple}, c, e, order) where M
        rows = map(r -> ntuple(j -> j <= length(r) ? Float64(r[j]) : 0.0, Val(M)), a)
        new{M,M + 1}(rows, c, e, order)
    end
end

"""
    tableau(scheme::MultistageScheme)
    starting_tableau(scheme::MultistageScheme)
    stage_diagonal(scheme::MultistageScheme)

The `Tableau` of the scheme, and the one of the first step of a run, when no rate is known: the same number of stages, the
weights of F₁ zero. `stage_diagonal` is γ, the diagonal coefficient of every stage of both.
"""
function tableau end
function starting_tableau end
function stage_diagonal end
contract(::Type{<:MultistageScheme}) = (required=(tableau, starting_tableau, stage_diagonal), optional=())
stage_tableau(s::MultistageScheme, step) = step.history < 2 ? starting_tableau(s) : tableau(s)

n_stages(scheme) = 1
n_stages(s::MultistageScheme) = length(tableau(s).c)

stage_diagonal(::TRBDF2) = TRBDF2_γ
const TRBDF2_γ, TRBDF2_w = 1 - sqrt(2)/2, sqrt(2)/4
tableau(::TRBDF2) = Tableau(((TRBDF2_γ,), (TRBDF2_w, TRBDF2_w)), (2TRBDF2_γ, 1.0),
    (TRBDF2_w - (1 - TRBDF2_w)/3, TRBDF2_w - (3TRBDF2_w + 1)/3, 2TRBDF2_γ/3), 3)
starting_tableau(::TRBDF2) = Tableau(((), (0.0, 1 - TRBDF2_γ)), (TRBDF2_γ, 1.0), (0.0, 0.0, 0.0), 3)

stage_diagonal(::ESDIRK3) = ESDIRK3_γ
const ESDIRK3_γ = 1767732205903/4055673282236 # the root of x³ - 3x² + 3x/2 - 1/6 of Alexander's scheme, the starting one
tableau(::ESDIRK3) = Tableau(((ESDIRK3_γ,), (2746238789719/10658868560708, -640167445237/6845629431997),
        (1471266399579/7840856788654, -4482444167858/7529755066697, 11266239266428/11593286722821)), (2ESDIRK3_γ, 3/5, 1.0),
    (1471266399579/7840856788654 - 2756255671327/12835298489170, -4482444167858/7529755066697 + 10771552573575/22201958757719,
        11266239266428/11593286722821 - 9247589265047/10645013368117, ESDIRK3_γ - 2193209047091/5459859503100), 3)
starting_tableau(::ESDIRK3) = (g = ESDIRK3_γ; Tableau(((), (0.0, (1 - g)/2), (0.0, -(6g^2 - 16g + 1)/4, (6g^2 - 20g + 5)/4)),
    (g, (1 + g)/2, 1.0), (0.0, 0.0, 0.0, 0.0), 3))

stage_diagonal(::ESDIRK4) = 1/4
tableau(::ESDIRK4) = Tableau(((1/4,), (8611/62500, -1743/31250), (5012029/34652500, -654441/2922500, 174375/388108),
        (15267082809/155376265600, -71443401/120774400, 730878875/902184768, 2285395/8070912),
        (82889/524892, 0.0, 15625/83664, 69875/102672, -2260/8211)), (1/2, 83/250, 31/50, 17/20, 1.0),
    (82889/524892 - 4586570599/29645900160, 0.0, 15625/83664 - 178811875/945068544, 69875/102672 - 814220225/1159782912,
        -2260/8211 + 3700637/11593932, 1/4 - 61727/225920), 4)
# the scheme of Hairer and Wanner (IV.6)
starting_tableau(::ESDIRK4) = Tableau(((), (0.0, 1/2), (0.0, 17/50, -1/25), (0.0, 371/1360, -137/2720, 15/544),
    (0.0, 25/24, -49/48, 125/16, -85/12)), (1/4, 3/4, 11/20, 1/2, 1.0), (0.0, 0.0, 0.0, 0.0, 0.0, 0.0), 4)

# ∂ρφ/∂t at a stage = (ρφ - ρφⁿ)/(γΔt) - r/γ, with r = Σⱼ aⱼFⱼ the rates before it in place of a scheme's old rate
keeps_rate(::MultistageScheme) = true
@inline diagonal_weight(s, step) = oftype(step.dt, 1/stage_diagonal(s))
@inline ddt_weights(s::MultistageScheme, step) = (c = diagonal_weight(s, step); (c, (c,)))
@inline ddt_source(s::MultistageScheme, ρφ_olds, rate_old, vol, step) =
    diagonal_weight(s, step)*(ρφ_olds[1]*(old_volume(vol, 1)/step.dt) + rate_old*old_volume(vol, 1))
@inline rate_part(s::MultistageScheme, rate_old, step) = -diagonal_weight(s, step)*rate_old
@inline next_rate(s::MultistageScheme, ρφ, ρφ_old, rate_old, step) = diagonal_weight(s, step)*((ρφ - ρφ_old)/step.dt - rate_old)

# the fraction of the step the first solve is at
first_fraction(s, step) = step_alphas(s, step)[2]
first_fraction(s::MultistageScheme, step) = oftype(step.dt, first(stage_tableau(s, step).c))

# NEW SECTION: histories

# the valid levels a scheme keeps: old levels and, for a scheme that keeps one, the rate
history_levels(scheme) = previous_levels(scheme) + keeps_rate(scheme)

function check_clock(term, clock)
    isnothing(term) || ddt_scheme(term.type) isa SteadyState || !iszero(clock.dt) || throw(ArgumentError(
        "a $(nameof(typeof(ddt_scheme(term.type)))) Time term needs the clock of the step (its dt is zero): bind the " *
        "equation with `region=` or `clock=`"))
    nothing
end

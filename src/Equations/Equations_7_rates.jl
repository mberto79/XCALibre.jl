# NEW SECTION: rates of explicit quantities

# the time scheme of the region, the bound quantity and its old levels (`nothing` for a derived rate), the result, and
# under a scheme that keeps a rate the old level of the result: the rate at tⁿ, to which the driver advances it
struct Rate{S,Q,O,R,P,C}
    scheme::S
    q::Q
    q0::O
    result::R
    prev::P
    clock::C
end

"""
    rate(q; region, result)
    rate(; region, result)

The rate dq/dt of a quantity read explicitly (dp/dt in an energy equation) into `result`, with the time scheme of
`region`: zero in a steady run, (q - qⁿ)/Δt, the BDF2 difference of q, qⁿ and qⁿ⁻¹, or under a midpoint scheme
the rate at tⁿ⁺ᵅᵐ from q at tⁿ⁺ᵅᶠ, c(q - qⁿ)/Δt + (1 - α_m/γ)(dq/dt)ⁿ (2(q - qⁿ)/Δt under Crank-Nicolson). `rate(q; ...)` binds `q` and its old levels in `region`, evaluated by `ddt!(r)`;
`rate(; ...)` is a derived rate, evaluated by `ddt!(r, q, q0)`. The driver keeps the levels; a steady run keeps none.
"""
rate(q; region, result) = (s = region.numerics.time; Rate(s, _bound(s, q, region)..., result, _rate_history(s, region, result), region.clock))
rate(; region, result) = (s = region.numerics.time; Rate(s, nothing, nothing, result, _rate_history(s, region, result), region.clock))

_bound(s, q, region) = (q, ntuple(k -> old(region, q, k), previous_levels(s)))
_bound(::SteadyState, q, region) = (nothing, nothing)
_rate_history(s, region, result) = keeps_rate(s) ? keep_rate!(region, result) : nothing
_rate_history(::MultistageScheme, region, result) = keep_rate!(region, result, zero(result))

"""
    ddt!(r)
    ddt!(r, q, q0)

Evaluates the rate `r` (see `rate`) into its result, from its bound quantity or from `q` and its old level `q0` (arrays
or lazy broadcasts; `q0` may be the result itself), a tuple `(qⁿ, qⁿ⁻¹)` under a scheme with two old levels.
"""
ddt!(r::Rate) = (_ddt!(r.scheme, r); r.result)
ddt!(r::Rate, q, q0) = (_ddt!(r.scheme, r, q, q0 isa Tuple ? q0 : (q0,)); r.result)

_ddt!(s, r) = _ddt!(s, r, r.q.values, map(o -> o.values, r.q0))
_ddt!(::SteadyState, r) = nothing
_ddt!(::SteadyState, r, q, q0) = nothing
# (a₀q - Σₖ aₖqₖ)/Δt with the weights of the scheme, and its part of the rate of the step before
function _ddt!(s, r, q, q0)
    step = StepData(r.clock)
    a0, a = ddt_weights(s, step)
    @. r.result.values = (a0*q - $(Base.broadcasted(OldSum(a), q0...)))/step.dt + $(_rate_part(s, r.prev, step))
end
_rate_part(s, ::Nothing, step) = false
_rate_part(s, prev, step) = Base.broadcasted(rate_part, Ref(s), prev.values, Ref(step))

# the bound quantity whose rate is `target` (the scheme's time integration over the step): the rate is a₀q/Δt + old terms
function integrate!(r::Rate, target)
    ddt!(r)
    step = StepData(r.clock)
    @. r.q.values += (target - r.result.values)*$(step.dt/first(ddt_weights(r.scheme, step)))
end
integrate!(r::Rate{SteadyState}, target) = nothing

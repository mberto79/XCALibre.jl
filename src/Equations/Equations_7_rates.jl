# NEW SECTION: rates of explicit quantities

# the scheme of the Time term `term` of the equation the rate is a source of; under Crank-Nicolson `prev`, the old
# level of `result`, is the rate the step before ended with
struct Rate{T,Q,O,R,P,C}
    term::T
    q::Q
    q0::O
    result::R
    prev::P
    clock::C
end

"""
    rate(q, term; region, result)
    rate(term; region, result)

The rate dq/dt of a quantity read explicitly (dp/dt in an energy equation) into `result`, with the time scheme of the
Time term `term`: zero in a steady run, (q - qⁿ)/Δt, (1 + c)(q - qⁿ)/Δt - c (dq/dt)ⁿ under Crank-Nicolson, or the BDF2
difference of q, qⁿ and qⁿ⁻¹. `rate(q, ...)` binds `q` and its old levels in `region`, evaluated by `ddt!(r)`;
`rate(term; ...)` is a derived rate, evaluated by `ddt!(r, q, q0)`. The driver keeps the levels; a steady run keeps none.
"""
rate(q, term; region, result) = Rate(term, _bound(_rate_scheme(term), q, region)..., result,
    _rate_history(_rate_scheme(term), region, result), region.clock)
rate(term; region, result) = Rate(term, nothing, nothing, result, _rate_history(_rate_scheme(term), region, result), region.clock)

_rate_scheme(term) = Discretise.ddt_scheme(term.type)
_bound(s, q, region) = (q, ntuple(k -> old(region, q, k), previous_levels(s)))
_bound(::SteadyState, q, region) = (nothing, nothing)
_rate_history(s, region, result) = nothing
_rate_history(::Discretise.CNState, region, result) = old(region, result)

"""
    ddt!(r)
    ddt!(r, q, q0)

Evaluates the rate `r` (see `rate`) into its result, from its bound quantity or from `q` and its old level `q0` (arrays
or lazy broadcasts; `q0` may be the result itself), a tuple `(qⁿ, qⁿ⁻¹)` under a scheme with two old levels.
"""
ddt!(r::Rate) = (_ddt!(_rate_scheme(r.term), r); r.result)
ddt!(r::Rate, q, q0) = (_ddt!(_rate_scheme(r.term), r, q, q0 isa Tuple ? q0 : (q0,)); r.result)

_ddt!(s, r) = _ddt!(s, r, r.q.values, map(o -> o.values, r.q0))
_ddt!(::SteadyState, r) = nothing
_ddt!(::SteadyState, r, q, q0) = nothing
# (a₀q - Σₖ aₖqₖ)/Δt with the weights of a scheme without a rate
function _ddt!(s, r, q, q0)
    a0, a = ddt_weights(s, StepData(r.clock))
    dt = r.clock.dt
    @. r.result.values = (a0*q - $(Base.broadcasted(OldSum(a), q0...)))/dt
end
function _ddt!(s::Discretise.CNState, r, q, (q0,))
    dt, c = Float64(r.clock.dt), Discretise.cn_coefficient(s)
    @. r.result.values = (1 + c)*(q - q0)/dt - c*r.prev.values
end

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
Time term `term`: zero in a steady run, (q - qⁿ)/Δt, or (1 + c)(q - qⁿ)/Δt - c (dq/dt)ⁿ under Crank-Nicolson. `rate(q, ...)`
binds `q` and `old(region, q)`, evaluated by `ddt!(r)`; `rate(term; ...)` is a derived rate, evaluated by `ddt!(r, q, q0)`.
The driver keeps the levels; a steady run keeps none.
"""
rate(q, term; region, result) = Rate(term, _bound(term.type, q, region)..., result,
    _rate_history(term.type, region, result), region.clock)
rate(term; region, result) = Rate(term, nothing, nothing, result, _rate_history(term.type, region, result), region.clock)

_bound(t, q, region) = (q, old(region, q))
_bound(::Time{SteadyState}, q, region) = (nothing, nothing)
_rate_history(t, region, result) = nothing
_rate_history(::Time{CrankNicolson}, region, result) = old(region, result)

"""
    ddt!(r)
    ddt!(r, q, q0)

Evaluates the rate `r` (see `rate`) into its result, from its bound quantity or from `q` and its old level `q0` (arrays
or lazy broadcasts; `q0` may be the result itself).
"""
ddt!(r::Rate) = (_ddt!(r.term.type, r); r.result)
ddt!(r::Rate, q, q0) = (_ddt!(r.term.type, r, q, q0); r.result)

_ddt!(t, r) = _ddt!(t, r, r.q.values, r.q0.values)
_ddt!(::Time{SteadyState}, r) = nothing
_ddt!(::Time{SteadyState}, r, q, q0) = nothing
_ddt!(::Time{Euler}, r, q, q0) = (dt = r.clock.dt; @. r.result.values = (q - q0)/dt)
function _ddt!(t::Time{CrankNicolson,<:Discretise.CNState}, r, q, q0)
    dt, c = Float64(r.clock.dt), Discretise.cn_coefficient(t.state)
    @. r.result.values = (1 + c)*(q - q0)/dt - c*r.prev.values
end

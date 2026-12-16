# NEW SECTION: rates of explicit quantities

# the scheme of the Time term `term` of the equation the rate is a source of; under Crank-Nicolson its clock gives
# c and Δt of the step (until StepData), and `prev`, the old level of `result`, is the rate the step before ended with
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
rate(q, term; region, result) = _rate(term, q, region, result)
rate(term; region, result) = _rate(term, nothing, region, result)

function _rate(term, q, region, result)
    steady = term.type isa Time{SteadyState}
    bound = steady || isnothing(q) ? nothing : q
    Rate(term, bound, isnothing(bound) ? nothing : old(region, q), result, _rate_history(term.type, region, result),
        region.clock)
end
_rate_history(t, region, result) = nothing
_rate_history(::Time{CrankNicolson}, region, result) = old(region, result)

"""
    ddt!(r)
    ddt!(r, q, q0)

Evaluates the rate `r` (see `rate`) into its result, from its bound quantity or from `q` and its old level `q0` (arrays
or lazy broadcasts; `q0` may be the result itself).
"""
ddt!(r::Rate) = ddt!(r, r.q.values, r.q0.values)
ddt!(r::Rate{<:Any,Nothing,Nothing}) = ddt!(r, nothing, nothing)
ddt!(r::Rate, q, q0) = (_ddt!(r.term.type, r, q, q0); r.result)

_ddt!(::Time{SteadyState}, r, q, q0) = nothing
_ddt!(::Time{Euler}, r, q, q0) = (dt = r.clock.dt; @. r.result.values = (q - q0)/dt)
function _ddt!(t::Time{CrankNicolson,<:Discretise.CNState}, r, q, q0)
    _, dt, c = t.state.clock.v
    @. r.result.values = (1 + c)*(q - q0)/dt - c*r.prev.values
end

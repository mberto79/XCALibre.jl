export time_level!

# host: the step the levels were last advanced at and how many are valid (1: ρxⁿ, 2: ρxⁿ and ddtⁿ)
mutable struct CNLevels
    step::Int
    valid::Int
end
Adapt.adapt_structure(to, l::CNLevels) = l

# Old time levels of a Crank-Nicolson Time term, ddtⁿ⁺¹ = (1 + c)(ρxⁿ⁺¹ - ρxⁿ)/Δt - c ddtⁿ.
# The operator advances them at the first assembly of a step, so the solvers need no knowledge of the scheme;
# Δt and the previous Δt are the clock's, c follows from the levels the term holds.
struct CNState{F,A,S}
    ψ::F
    old::A      # ρxⁿ, one array per component
    ddt0::A     # ddtⁿ
    source::S   # S = (1 + c)ρxⁿ/Δt + c ddtⁿ, the source per unit volume (a field, read as `prev`)
    levels::CNLevels
end
Adapt.@adapt_structure CNState

# c of the step: ψ once ddtⁿ is valid, 0 on the backward-Euler first step
cn_coefficient(s::CNState) = s.levels.valid >= 2 ? Float64(s.ψ) : 0.0

# Crank-Nicolson as the time scheme contract sees it: 1 + c and c of the step
struct CNStep{T}
    factor::T
    c::T
end
CNStep(c) = CNStep(1 + c, c)
keeps_rate(::Union{CrankNicolson,CNStep}) = true
@inline ddt_diagonal(s::CNStep, ρ, vol, step) = s.factor*ρ*new_volume(vol)/step.dt
@inline ddt_source(s::CNStep, ρφ_olds, rate_old, vol, step) = (s.factor*ρφ_olds[1]/step.dt + s.c*rate_old)*old_volume(vol, 1)

_level_like(phi::ScalarField, mesh) = ScalarField(mesh)
_level_like(phi::VectorField, mesh) = VectorField(mesh)
_components(f::ScalarField) = (f.values,)
_components(f::VectorField) = (f.x.values, f.y.values, f.z.values)
_rho_values(r::ConstantScalar) = r.values
_rho_values(r) = r.values

function _cn_operator(ψ, phi)
    mesh = phi.mesh
    source = _level_like(phi, mesh)
    arrays() = map(similar, _components(source))
    F = value_type(mesh)
    state = CNState(F(ψ), arrays(), arrays(), source, CNLevels(typemin(Int), 0))
    Time{CrankNicolson,typeof(state)}(state)
end
ModelFramework.time_operator(T::CrankNicolson, phi) = _cn_operator(T.ψ, phi)

# kernels read the coefficients of the step, in the precision of the mesh
function Adapt.adapt_structure(::KernelView, t::Time{CrankNicolson,<:CNState})
    F = typeof(t.state.ψ)
    s = CNStep(F(1 + cn_coefficient(t.state)), F(cn_coefficient(t.state)))
    Time{CrankNicolson,typeof(s)}(s)
end

const CNTerm = Operator{<:Any,<:Any,<:Any,<:Time{CrankNicolson,<:CNState}}

# the levels a Crank-Nicolson term holds until 8b: arrays (restart data of its region) and the step they are at
time_state_arrays(term) = ()
time_state_arrays(t::CNTerm) = (:cn_old => t.type.state.old, :cn_ddt0 => t.type.state.ddt0)
checkpoint_state(t::CNTerm) = (; t.type.state.levels.step, t.type.state.levels.valid)
function restore_state!(t::CNTerm, data::NamedTuple)
    l = t.type.state.levels
    l.step, l.valid = data.step, data.valid
    nothing
end

"""
    time_level!(term, prev, rho_prev, clock)

Returns the field the Time term reads as its old level when the equation is discretised at the
step of `clock`. A Crank-Nicolson term advances its stored levels on the first call of a step and
returns its source field; other schemes return `prev`.
"""
time_level!(term, prev, rho_prev, clock) = (_check_dt(term, clock); prev)

_check_dt(::Nothing, clock) = nothing
_check_dt(term, clock) = ddt_scheme(term.type) isa SteadyState || !iszero(clock.dt) || throw(ArgumentError(
    "a $(nameof(typeof(_scheme(term.type)))) Time term needs the clock of the step (its dt is zero): bind the equation with `region=` or `clock=`"))
_scheme(::Time{T}) where T = ModelFramework._scheme_instance(T)

function time_level!(
    term::Operator{F,P,I,<:Time{CrankNicolson,<:CNState}}, prev, rho_prev, clock
    ) where {F,P,I}
    _check_dt(term, clock)
    s = term.type.state
    l = s.levels
    l.step == clock.step && return s.source # same step: same old level
    r = _rho_values(rho_prev)
    if l.valid == 0 # first step of the run: backward Euler
        foreach((o, x) -> (@. o = r*x), s.old, _components(prev))
        foreach(d -> fill!(d, zero(eltype(d))), s.ddt0)
    else # ddtⁿ of the completed step, then ρxⁿ
        c0, dt0 = cn_coefficient(s), Float64(clock.dt_prev)
        foreach(s.ddt0, s.old, _components(prev)) do d, o, x
            @. d = (1 + c0)*(r*x - o)/dt0 - c0*d
            @. o = r*x
        end
    end
    l.step = clock.step
    l.valid = min(l.valid + 1, 2)
    cn, step = CNStep(cn_coefficient(s)), StepData(clock)
    foreach(_components(s.source), s.old, s.ddt0) do b, o, d
        b .= ddt_source.(Ref(cn), tuple.(o), d, one(eltype(b)), Ref(step))
    end
    s.source
end

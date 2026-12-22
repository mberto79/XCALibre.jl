# NEW SECTION: time-step constraint contract

# Courant criterion: courant_rate!(rate, criterion, model) fills the cell rates λ (1/s),
# so that the cell Courant number is λ·dt. Solver-specific criteria live with their solver.
abstract type CourantCriterion end

# Time-step limit: max_time_step(limit, model) returns this rank's upper bound on dt
# (Inf for none). Limits apply in every time-stepping mode, fixed dt included.
abstract type TimeStepLimit end

# Courant number a criterion is held to under Adaptive
target_courant(::CourantCriterion, mode) = mode.max_courant

contract(::Type{<:CourantCriterion}) = (required=(courant_rate!,), optional=(target_courant,))
contract(::Type{<:TimeStepLimit}) = (required=(max_time_step,), optional=())

# Mode (runtime.mode): update_dt!(ctrl, mode, model, iteration) sets, with
# set_time_step!, the dt of `iteration` from the Courant numbers of ctrl

# NEW SECTION: convective Courant number |U|/Δx, Δx = V^(1/d)

struct ConvectiveCo <: CourantCriterion end

function courant_rate!(rate, ::ConvectiveCo, model)
    mesh, U = model.domain, model.flow.U
    V, dim = mesh.cells.volume, Val(_mesh_dim(mesh))
    foreach_cell(i -> rate[i] = norm(U[i])/_cell_length(V[i], dim), rate)
end

@inline _cell_length(volume, ::Val{2}) = sqrt(volume)
@inline _cell_length(volume, ::Val{3}) = volume^(one(volume)/typeof(volume)(3))

# NEW SECTION: face-flux Courant number ½ w Σ|F_f|/V, |U|/Δx for a uniform flow through a uniform cell

# a criterion over face fluxes gives face_flux(c, fID) ≥ 0 and may weight cells by cell_weight(c, cID)
abstract type FluxCourant <: CourantCriterion end
function face_flux end
@inline cell_weight(::FluxCourant, cID) = true

function courant_rate!(rate, c::FluxCourant, model)
    mesh = model.domain
    surface_sum!((f, s, i, j) -> face_flux(c, f), rate, mesh)
    V = mesh.cells.volume
    foreach_cell(i -> rate[i] = cell_weight(c, i)*rate[i]/(2*V[i]), rate)
end

# NEW SECTION: the error of a step

# the last error estimate of a multi-stage scheme over the tolerance of `Adaptive`, that of the step before, and the step
# it belongs to; an estimate of size O(Δt^order)
mutable struct ErrorControl{T}
    const tolerance::T
    const order::Int
    error::T
    previous::T
    dt::T
    rejected::Int
end
error_control(mode, scheme, T) = nothing
function error_control(a::Adaptive, scheme, T)
    a.tolerance == Inf && return nothing
    a.tolerance > 0 || throw(ArgumentError("Adaptive: `tolerance` must be positive, got $(a.tolerance)"))
    scheme isa MultistageScheme || throw(ArgumentError("Adaptive(tolerance=...) needs a time scheme that estimates the error of " *
        "a step, TRBDF2(), ESDIRK3() or ESDIRK4(); got $(nameof(typeof(scheme)))"))
    any(!iszero, tableau(scheme).e) || throw(ArgumentError("Adaptive(tolerance=...): the tableau of $(nameof(typeof(scheme))) " *
        "has no error estimate (its `e` is zero)"))
    ErrorControl{T}(a.tolerance, tableau(scheme).order, zero(T), one(T), zero(T), 0)
end
# the step after `dt` that the last error allows, the proportional-integral controller of Kennedy and Carpenter; `dt`
# itself until an error is known
max_error_step(::Nothing, dt) = Inf
max_error_step(e::ErrorControl{T}, dt) where T = iszero(e.dt) ? dt : iszero(e.error) ? T(Inf) :
    e.dt*T(0.9)*e.error^T(-0.7/e.order)*e.previous^T(0.4/e.order)
# the smaller step of a rejected one
retry_step(e::ErrorControl{T}, a::Adaptive, error, dt) where T = dt*clamp(T(0.9)*error^T(-1/e.order), T(min(a.min_shrink, 0.9)), T(0.9))

checkpoint_state(e::ErrorControl) = (e.error, e.previous, e.dt, e.rejected)
restore_state!(e::ErrorControl, state::Tuple) = ((e.error, e.previous, e.dt, e.rejected) = state; nothing)

# NEW SECTION: time-step control

# `dt` is the global time step (the time increment under LocalTimeStepping); `rate` holds the cell
# time steps under LTS.
mutable struct TimeStepControl{C<:Tuple,L<:Tuple,A,V<:AbstractVector,TF<:Real,N,E}
    const criteria::C
    const limits::L
    const mode::A
    const explicit::Bool
    const monitor::Bool
    const rate::V
    dt::TF
    max_rate::NTuple{N,TF}
    courant::NTuple{N,TF}
    mean::Bool # volume means too, for a bound Courant monitor (one all-reduce more per step)
    mean_courant::NTuple{N,TF}
    const volume::TF # of the owned cells of every rank
    const error::E # ErrorControl of a multi-stage scheme, or nothing
end

# explicit: dt never held above the stability limit by min_shrink, LTS allowed; monitor=false: no Courant numbers
# under a fixed dt; dt: the clock's step, so a rebound run continues it
function TimeStepControl(criteria::Tuple, model; mode=nothing, dt, limits::Tuple=(), explicit::Bool=false,
        monitor::Bool=true, scheme=nothing)
    _check_mode(mode, criteria, limits, explicit)
    TF = value_type(model.domain)
    mesh = model.domain
    rate = ScalarField(mesh).values
    dt = TF(dt)
    zs = map(_ -> zero(TF), criteria)
    volume = global_sum(sum(owned(mesh, mesh.cells.volume)), mesh)
    ctrl = TimeStepControl(criteria, limits, mode, explicit, monitor, rate, dt, zs, zs, false, zs, volume,
        error_control(mode, scheme, TF))
    _limit_dt!(ctrl, model)
    return ctrl
end

_check_mode(mode, criteria, limits, explicit) = nothing
function _check_mode(::LocalTimeStepping, criteria, limits, explicit)
    explicit || throw(ArgumentError("LocalTimeStepping is only supported by the explicit density-based solver"))
    length(criteria) == 1 && isempty(limits) ||
        throw(ArgumentError("LocalTimeStepping takes one Courant criterion and no time-step limits"))
    return nothing
end

# the step and the Courant numbers it was set from are carried to the next step
checkpoint_state(c::TimeStepControl) = (; c.dt, c.max_rate, c.courant, c.mean_courant, error=isnothing(c.error) ? nothing : checkpoint_state(c.error))
function restore_state!(c::TimeStepControl, data::NamedTuple)
    c.dt, c.max_rate, c.courant = data.dt, data.max_rate, data.courant
    c.mean_courant = get(data, :mean_courant, c.mean_courant) # older checkpoints hold none
    isnothing(c.error) || isnothing(get(data, :error, nothing)) || restore_state!(c.error, data.error)
    nothing
end

time_step(ctrl::TimeStepControl) = ctrl.dt

# the step `dt` (the controller's by default) taken from the clock's time: an adaptive step lands on the clock's
# landing time; ctrl.dt stays the controller's, so the steps after it are not held back by max_grow
landed_step(ctrl::TimeStepControl, clock, dt=ctrl.dt) = _landed_step(ctrl.mode, dt, clock)
_landed_step(::Adaptive, dt, clock) = landed(dt, clock)
_landed_step(mode, dt, clock) = dt
courant_numbers(ctrl::TimeStepControl) = ctrl.courant
mean_courant_numbers(ctrl::TimeStepControl) = ctrl.mean_courant

# step of the explicit update: per cell under LocalTimeStepping, else the global dt
cell_time_step(ctrl::TimeStepControl) = _cell_time_step(ctrl, ctrl.mode)
_cell_time_step(ctrl, ::LocalTimeStepping) = ctrl.rate
_cell_time_step(ctrl, mode) = ctrl.dt

# Courant numbers at the current dt, then the dt of `iteration` from the mode and the limits
function update_time_step!(ctrl::TimeStepControl, model, iteration::Integer)
    if ctrl.monitor || !isnothing(ctrl.mode)
        rates = map(c -> _rates!(ctrl.rate, c, model, ctrl.mean), ctrl.criteria)
        ctrl.max_rate = map(first, rates)
        ctrl.courant = map(λ -> λ * ctrl.dt, ctrl.max_rate)
        ctrl.mean_courant = map(r -> last(r) * ctrl.dt / ctrl.volume, rates)
    end
    update_dt!(ctrl, ctrl.mode, model, iteration)
    _limit_dt!(ctrl, model)
    return ctrl
end

# the largest cell rate and, if `mean`, the volume integral of the rates, over the owned cells of every rank
function _rates!(rate, criterion, model, mean)
    courant_rate!(rate, criterion, model)
    mesh = model.domain
    r = owned(mesh, rate)
    global_max(maximum(r), mesh), mean ? global_sum(dot(r, owned(mesh, mesh.cells.volume)), mesh) : zero(eltype(r))
end


update_dt!(ctrl, ::Nothing, model, iteration) = nothing

function update_dt!(ctrl, a::Adaptive, model, iteration)
    isempty(ctrl.criteria) && isnothing(ctrl.error) && return nothing # model limits only
    TF = typeof(ctrl.dt)
    factor = minimum(map((c, Co) -> TF(target_courant(c, a)) / (Co + eps(TF)), ctrl.criteria, ctrl.courant); init=TF(a.max_grow))
    factor = min(factor, TF(max_error_step(ctrl.error, ctrl.dt)/ctrl.dt))
    shrink = ctrl.explicit ? zero(TF) : TF(a.min_shrink)
    set_time_step!(ctrl, ctrl.dt * clamp(factor, shrink, TF(a.max_grow)))
end

# cell steps cfl/λ, Courant number ramped from start_courant to max_courant
function update_dt!(ctrl, a::LocalTimeStepping, model, iteration)
    TF = typeof(ctrl.dt)
    frac = a.ramp > 0 ? min(one(TF), TF(iteration - 1) / TF(a.ramp)) : one(TF)
    cfl = TF(a.start_courant + (a.max_courant - a.start_courant) * frac)
    rate = ctrl.rate
    @. rate = cfl / (rate + TF(1e-30))
    ctrl.dt = cfl / (ctrl.max_rate[1] + TF(1e-30))
    return nothing
end

# the step of the implicit Time terms in a run whose algorithm sets the time itself (the clock's dt);
# under LocalTimeStepping the turbulence step (min, mean or max of the cell steps)
terms_dt(ctrl, mesh) = _terms_dt(ctrl, ctrl.mode, mesh)
_terms_dt(ctrl, mode, mesh) = ctrl.dt
_terms_dt(ctrl, a::LocalTimeStepping, mesh) = typeof(ctrl.dt)(_reduce_dt(a.turbulence_dt, ctrl.rate, ctrl.dt, mesh))

_reduce_dt(::MinDt, dt_cell, dt_min, mesh) = dt_min
_reduce_dt(::MaxDt, dt_cell, dt_min, mesh) = global_max(maximum(owned(mesh, dt_cell)), mesh)
function _reduce_dt(::MeanDt, dt_cell, dt_min, mesh)
    dt = owned(mesh, dt_cell)
    sums = global_sum([sum(dt), length(dt)], mesh)
    return sums[1] / sums[2]
end

_limit_dt!(ctrl, model) = _limit_dt!(ctrl, ctrl.limits, model)
_limit_dt!(ctrl, ::Tuple{}, model) = nothing
function _limit_dt!(ctrl, limits::Tuple, model)
    dt_max = global_min(minimum(map(l -> max_time_step(l, model), limits)), model.domain)
    dt_max < ctrl.dt && set_time_step!(ctrl, typeof(ctrl.dt)(dt_max))
    return nothing
end

set_time_step!(ctrl, dt) = (ctrl.dt = dt; nothing)

# the first time step of `runtime` (or that of the restart it read)
host_dt(runtime, TF) = TF(runtime.dt[1])

# NEW SECTION: the control of a transient algorithm, built by the driver at bind

"""
    courant_criteria(solver)

The Courant criteria a transient algorithm holds its step to, on the bound algorithm (a criterion may
read its fields). Default `(ConvectiveCo(),)` with a flow, none without; `VOFPISO` adds `InterfaceCo`.
"""
courant_criteria(solver::Bound) = flow_criteria(hasproperty(solver.region.models, :flow) ? solver.region.models.flow : nothing)
flow_criteria(::Nothing) = ()
flow_criteria(flow) = (ConvectiveCo(),)

"""
    time_step_limits(solver)

The `TimeStepLimit`s of a transient algorithm itself (the film's capillary limit); a model limits the
step with `max_dt`. Default none.
"""
time_step_limits(solver::Bound) = ()

# explicit time integration: the step is never held above the stability limit, and LocalTimeStepping is allowed
explicit(::Type{<:AbstractAlgorithm}) = false

# the step limit of a model with a `max_dt` method
struct ModelLimit{M} <: TimeStepLimit
    model::M
end
max_time_step(l::ModelLimit, args...) = max_dt(l.model)

function time_step_control(s::Bound{<:AbstractAlgorithm}, mode)
    limits = (time_step_limits(s)..., map(ModelLimit, reduce((a, m) -> (a..., step_limits(m)...), s.models; init=()))...)
    A = typeof(s.params)
    TimeStepControl(courant_criteria(s), s.region.models; mode, limits, explicit=explicit(A),
        monitor=!explicit(A), dt=s.region.clock.dt, scheme=time_scheme(s.region.numerics, true))
end

# the step after this one, from its Courant numbers and the limits; an explicit algorithm sets its own as a step starts
next_time_step!(s::Bound) = _next_time_step!(s.dt_control, s)
_next_time_step!(::Nothing, s) = nothing
_next_time_step!(c::TimeStepControl, s) = explicit(typeof(s.params)) ||
    update_time_step!(c, s.region.models, s.region.clock.step + 1)

step_dt(s::Bound{<:AbstractAlgorithm}) = _step_dt(s.dt_control, s.region.clock)
_step_dt(::Nothing, clock) = nothing
_step_dt(c::TimeStepControl, clock) = landed_step(c, clock)

const MAX_TRIES = 10
# whether the error of the step is within the tolerance of its control; if not, the step is started again with a smaller Δt
accept_step!(sim::Simulation, before, tries) = _accept_step!(error_control(sim), sim, before, tries)
_accept_step!(::Nothing, sim, before, tries) = true
function _accept_step!(e::ErrorControl, sim, before, tries)
    c, ctrl = sim.clock, sim.algorithm.dt_control
    c.history < 2 && return true # the scheme that starts a run has no estimate
    error = step_error!(sim.levels, c, _mesh(sim))/e.tolerance
    error > 1 && tries == MAX_TRIES && _report_rank(sim) && @warn "step $(c.step): the estimated error stays above the tolerance " *
        "after $tries smaller steps; are the linear solves converged well below it?" maxlog=1
    if !(1 < error < Inf) || tries == MAX_TRIES # a non-finite error is that of a run about to stop
        # a step cut short to land on an output time says nothing of the next
        c.dt < ctrl.dt || ((e.previous, e.error, e.dt) = (iszero(e.error) ? one(error) : e.error, error, c.dt))
        return true
    end
    e.rejected += 1
    set_time_step!(ctrl, retry_step(e, ctrl.mode, error, c.dt))
    restart_step!(sim.levels, c, ctrl.dt)
    bcs = region_boundaries(sim.region)
    restore_boundary_states!(bcs, before)
    begin_boundaries_step!(bcs, c)
    foreach(q -> empty!(q.state.history), sim.region.equations) # the log holds the solves of the step taken
    false
end
error_control(sim::Simulation) = _error_control(sim.algorithm.dt_control)
_error_control(::Nothing) = nothing
_error_control(c::TimeStepControl) = c.error
# what a step changes as it begins, for a step that may be taken again: the states of the boundary conditions
retry_state(sim) = isnothing(error_control(sim)) ? nothing : deepcopy(boundary_states(region_boundaries(sim.region)))

# NEW SECTION: steady runs

# steady solvers read dt as an iteration counter; a time-stepping mode would be ignored
check_steady_runtime(model, runtime) = _check_steady_runtime(model.time, runtime, model.domain)
_check_steady_runtime(time, runtime, mesh) = nothing
function _check_steady_runtime(::Steady, runtime, mesh)
    isnothing(runtime.mode) || throw(ArgumentError(
        "$(nameof(typeof(runtime.mode))) needs a Transient() model; a steady run takes no `dt`"))
    dt = host_dt(runtime, Float64)
    isinteger(dt) || !is_report_rank(mesh) ||
        @warn "Steady run: `dt=$dt` is only an iteration counter; give none"
    return nothing
end

# NEW SECTION: the Courant monitor

export Courant

"""
    Courant(; every=Iterations(1), start=nothing, stop=nothing, name=nothing, format=CSV())

Monitor of the maximum and volume-mean cell Courant numbers of the algorithm's Courant criteria, as its time-step
control computes them (`|U| Δt / Δx` with `Δx = V^(1/d)` for the convective one). Columns `max` and `mean`, then
`<kind>_max` and `<kind>_mean` for each further criterion (`interface_max` of `InterfaceCo`); series
`postProcessing/courant.csv`. On by default in a transient run that writes output (`output` not `nothing`) of an
algorithm with Courant criteria.
"""
struct Courant{E,S,B,N,O,C} <: AbstractMonitor
    every::E
    start::S
    stop::B
    name::N
    format::O
    control::C # the TimeStepControl it reads, bound by the simulation
end
Courant(; every=Iterations(1), start=nothing, stop=nothing, name=nothing, format=CSV(), control=nothing) =
    Courant(every, start, stop, name, format, control)
update!(::Courant, region) = nothing
function row(m::Courant, region)
    c = m.control
    names = map((k, x) -> k == 1 ? (:max, :mean) : (Symbol(courant_kind(x), :_max), Symbol(courant_kind(x), :_mean)),
        ntuple(identity, length(c.criteria)), c.criteria)
    NamedTuple{_flat(names)}(_flat(map(tuple, c.courant, c.mean_courant)))
end
row_units(m::Courant, region) = map(_ -> SI.dimensionless, row(m, region))

# `InterfaceCo` gives `interface`
courant_kind(c::CourantCriterion) = Symbol(lowercase(replace(string(nameof(typeof(c))), r"Co$" => "")))

# the Courant monitors read the time-step control; a transient run with output whose control computes Courant numbers
# adds one
function with_courant(monitors, ctrl, output)
    ms = monitors === nothing ? () : monitors isa AbstractMonitor ? (monitors,) : Tuple(monitors)
    bound = map(m -> m isa Courant ? _bind_courant(m, ctrl) : m, ms)
    default = !isnothing(output) && _courant_default(ctrl) && !any(m -> m isa Courant, ms)
    default ? (bound..., _bind_courant(Courant(), ctrl)) : bound
end
_bind_courant(m, ::Nothing) = throw(ArgumentError("Courant() reads the time-step control of a transient run"))
_bind_courant(m, ctrl) = _courant_default(ctrl) ? (ctrl.mean = true; @set m.control = ctrl) : throw(ArgumentError(
    "Courant(): this run computes no Courant numbers (an algorithm without Courant criteria, or one that reports none at a fixed dt)"))
_courant_default(::Nothing) = false
_courant_default(c::TimeStepControl) = !isempty(c.criteria) && (c.monitor || !isnothing(c.mode))

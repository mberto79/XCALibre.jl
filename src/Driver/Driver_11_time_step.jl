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
        monitor::Bool=true, scheme=nothing, rate=ScalarField(model.domain).values)
    _check_mode(mode, criteria, limits, explicit)
    TF = float_type(model.domain)
    mesh = model.domain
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

# the step `dt` taken from the clock's time: an adaptive step lands on `target`; that of the controller stays, so the steps
# after it are not held back by max_grow
landed_step(::Adaptive, dt, clock, target) = landed(dt, clock.time, target)
landed_step(mode, dt, clock, target) = dt
courant_numbers(ctrl::TimeStepControl) = ctrl.courant
mean_courant_numbers(ctrl::TimeStepControl) = ctrl.mean_courant

# step of the explicit update: per cell under LocalTimeStepping, else that of the clock
cell_time_step(ctrl::TimeStepControl, clock) = _cell_time_step(ctrl.mode, ctrl, clock)
_cell_time_step(::LocalTimeStepping, ctrl, clock) = ctrl.rate
_cell_time_step(mode, ctrl, clock) = clock.dt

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
    λ = plain(maximum(r; init=zero(eltype(r))))
    global_max(λ, mesh), mean ? global_sum(plain(dot(r, owned(mesh, mesh.cells.volume))), mesh) : zero(λ)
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

# the step of the clock and of the implicit Time terms;
# under LocalTimeStepping the turbulence step (min, mean or max of the cell steps)
terms_dt(ctrl, mesh) = _terms_dt(ctrl, ctrl.mode, mesh)
_terms_dt(ctrl, mode, mesh) = ctrl.dt
_terms_dt(ctrl, a::LocalTimeStepping, mesh) = typeof(ctrl.dt)(_reduce_dt(a.turbulence_dt, ctrl.rate, ctrl.dt, mesh))

_reduce_dt(::MinDt, dt_cell, dt_min, mesh) = dt_min
_reduce_dt(::MaxDt, dt_cell, dt_min, mesh) = global_max(plain(maximum(owned(mesh, dt_cell); init=zero(eltype(dt_cell)))), mesh)
function _reduce_dt(::MeanDt, dt_cell, dt_min, mesh)
    dt = owned(mesh, dt_cell)
    sums = global_sum([plain(sum(dt)), length(dt)], mesh)
    return sums[1] / sums[2]
end

_limit_dt!(ctrl, model) = _limit_dt!(ctrl, ctrl.limits, model)
_limit_dt!(ctrl, ::Tuple{}, model) = nothing
function _limit_dt!(ctrl, limits::Tuple, model)
    dt_max = global_min(minimum(map(l -> plain(max_time_step(l, model)), limits)), model.domain)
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
    A, rate = typeof(s.params), ScalarField(domain(s.region))
    mode isa LocalTimeStepping && restart_data!(s.region, :cell_dt, rate) # made at the end of a step for the next
    TimeStepControl(courant_criteria(s), s.region.models; mode, limits, rate=rate.values, explicit=explicit(A),
        monitor=!explicit(A), dt=s.region.clock.dt, scheme=time_scheme(s.region.numerics, true))
end

# the step after this one, the smallest the regions and components allow
function next_time_step!(sim::Simulation)
    foreach(r -> _launched(() -> next_time_step!(r.algorithm), r), sim.runs)
    share_time_step!(sim.runs, sim.components)
end
# a control without a Courant or error criterion does not grow its step, so only its limits count
_holds_step(c::TimeStepControl) = isnothing(c.mode) || !isempty(c.criteria) || !isnothing(c.error)
function share_time_step!(runs, components=())
    limits = [Float64(max_dt(m)) for c ∈ components for m ∈ step_limits(c.model)]
    length(runs) == 1 && isempty(limits) && return nothing
    controls = [(r.algorithm.dt_control, r.region.models) for r ∈ runs if !isnothing(r.algorithm.dt_control)]
    isempty(controls) && return nothing
    held = [c.dt for (c, _) ∈ controls if _holds_step(c)]
    dt = minimum(isempty(held) ? [c.dt for (c, _) ∈ controls] : held)
    dt = oftype(dt, minimum(limits; init=Float64(dt)))
    for (c, model) ∈ controls
        set_time_step!(c, dt)
        _limit_dt!(c, model)
        dt = c.dt
    end
    foreach(((c, _),) -> set_time_step!(c, dt), controls)
end

# of one region, from its Courant numbers and the limits
next_time_step!(s::Bound) = _next_time_step!(s.dt_control, s)
_next_time_step!(::Nothing, s) = nothing
_next_time_step!(c::TimeStepControl, s) = update_time_step!(c, s.region.models, s.region.clock.step + 1)
# before the first step: an explicit one obeys its stability limit from the start; results hold no steps of the cells
function start_time_step!(sim::Simulation, afresh)
    foreach(r -> _launched(() -> _start_time_step!(r.algorithm.dt_control, r.algorithm, afresh), r), sim.runs)
    share_time_step!(sim.runs, sim.components)
end
_start_time_step!(::Nothing, s, afresh) = nothing
_start_time_step!(c::TimeStepControl, s, afresh) =
    c.explicit && (afresh || c.mode isa LocalTimeStepping && all(iszero, c.max_rate)) ? _next_time_step!(c, s) : nothing

step_dt(s::Bound{<:AbstractAlgorithm}, target) = _step_dt(s.dt_control, s.region, target)
_step_dt(::Nothing, region, target) = nothing
_step_dt(c::TimeStepControl, region, target) = landed_step(c.mode, terms_dt(c, mesh(region)), region.clock, target)

const MAX_TRIES = 10
# whether the error of the step, the largest of the regions, is within the tolerance; if not, every region starts the
# step again with a smaller Δt
accept_step!(sim::Simulation, before, tries) = _accept_step!(error_control(sim), sim, before, tries)::Bool
_accept_step!(::Nothing, sim, before, tries) = true
function _accept_step!(e::ErrorControl, sim, before, tries)
    c, ctrls = sim.clock, [r.algorithm.dt_control for r ∈ sim.runs]
    ctrl = first(ctrls)
    c.history < 2 && return true # the scheme that starts a run has no estimate
    error = step_error!(sim)/e.tolerance
    error > 1 && tries == MAX_TRIES && _report_rank(sim) && @warn "step $(c.step): the estimated error stays above the tolerance " *
        "after $tries smaller steps; are the linear solves converged well below it?" maxlog=1
    if !(1 < error < Inf) || tries == MAX_TRIES # a non-finite error is that of a run about to stop
        # a step cut short to land on an output time says nothing of the next
        c.dt < ctrl.dt || foreach(k -> note_error!(k.error, error, c.dt), ctrls)
        return true
    end
    dt = retry_step(e, ctrl.mode, error, c.dt)
    foreach(k -> (k.error.rejected += 1; set_time_step!(k, dt)), ctrls)
    s, w = _scheme(sim), sim.window
    foreach(r -> _launched(() -> reject_step!(r.levels, c, dt), r), sim.runs)
    reopen_step!(w, c, dt)
    foreach(r -> _launched(() -> make_sources!(r.levels, StepData(c), 1), r), sim.runs)
    evaluate_at!(w, c, s)
    foreach((r, states) -> _launched(() -> restart_region!(r, states), r), sim.runs, before.regions)
    foreach((i, state) -> restore_sides!(i.sides, state), sim.interfaces, before.interfaces)
    foreach((k, state) -> (restore_values!(k, state); begin_step!(k.model)), sim.components, before.components)
    false
end
note_error!(e::ErrorControl, error, dt) = ((e.previous, e.error, e.dt) = (iszero(e.error) ? one(error) : e.error, error, dt); nothing)
region_error(r) = (m = mesh(r.region); error_sums!(r.levels, r.region.clock, m.cells.volume, x -> owned(m, x)))
# one reduction for every region
function step_error!(sim)
    s = mapreduce(r -> _launched(() -> region_error(r), r), vcat, sim.runs)
    largest_error(isempty(s) ? s : global_sum(s, _mesh(sim)))
end
function restart_region!((; region, algorithm), before)
    restore_boundary_states!(region_boundaries(region), before.boundaries)
    foreach(restore_state!, algorithm.models, before.models)
    begin_region_step!(region, algorithm)
    foreach(q -> empty!(q.state.history), region.equations) # the log holds the solves of the step taken
end
error_control(sim::Simulation) = error_control(first(sim.runs).algorithm)
error_control(s::Bound) = _error_control(s.dt_control)
_error_control(::Nothing) = nothing
_error_control(c::TimeStepControl) = c.error
# what a step changes beside fields, for one that may be taken again
retry_state(sim) = isnothing(error_control(sim)) ? nothing :
    (regions=[deepcopy((; boundaries=boundary_states(region_boundaries(r.region)), models=map(checkpoint_state, r.algorithm.models))) for r ∈ sim.runs],
        interfaces=[deepcopy(sides_state(i.sides)) for i ∈ sim.interfaces],
        components=[deepcopy(component_state(c)) for c ∈ sim.components])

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

# a Courant monitor reads the time-step control of its region
with_control(m, ctrl) = m
watches(::Courant, r) = _courant_default(r.algorithm.dt_control)
with_control(m::Courant, ctrl) = _bind_courant(m, ctrl)
_bind_courant(m, ::Nothing) = throw(ArgumentError("Courant() reads the time-step control of a transient run"))
_bind_courant(m, ctrl) = _courant_default(ctrl) ? (ctrl.mean = true; @set m.control = ctrl) : throw(ArgumentError(
    "Courant(): this run computes no Courant numbers (an algorithm without Courant criteria, or one that reports none at a fixed dt)"))
_courant_default(::Nothing) = false
_courant_default(c::TimeStepControl) = !isempty(c.criteria) && (c.monitor || !isnothing(c.mode))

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
    # the gradients of the fields put back, those an algorithm keeps first: ∇U gives the face velocity that a pressure condition may read
    ∇s = filter(x -> x isa Grad, collect(Any, getfield(algorithm, :parts)))
    foreach(grad!, sort!(∇s; by=∇ -> !∇.kept[]))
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

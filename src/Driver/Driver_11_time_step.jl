# NEW SECTION: time-step constraint contract

# Courant criterion: courant_rate!(rate, criterion, model, config) fills the cell rates λ (1/s),
# so that the cell Courant number is λ·dt. Solver-specific criteria live with their solver.
abstract type CourantCriterion end

# Time-step limit: max_time_step(limit, model, config) returns this rank's upper bound on dt
# (Inf for none). Limits apply in every time-stepping mode, fixed dt included.
abstract type TimeStepLimit end

# Courant number a criterion is held to under AdaptiveTimeStepping
target_courant(::CourantCriterion, mode) = mode.maxCo

contract(::Type{<:CourantCriterion}) = (required=(courant_rate!,), optional=(target_courant,))
contract(::Type{<:TimeStepLimit}) = (required=(max_time_step,), optional=())

# Mode (runtime.mode): update_dt!(ctrl, mode, model, config, iteration) sets, with
# set_time_step!, the dt of `iteration` from the Courant numbers of ctrl

# NEW SECTION: convective Courant number |U|/Δx, Δx = V^(1/d)

struct ConvectiveCo <: CourantCriterion end

function courant_rate!(rate, ::ConvectiveCo, model, config)
    mesh = model.domain
    launch!(_convective_rate!, length(rate), rate, model.flow.U, mesh.cells, Val(_mesh_dim(mesh)))
end

@kernel function _convective_rate!(rate, U, cells, dim)
    i = @index(Global)
    @inbounds rate[i] = norm(U[i]) / _cell_length(cells[i].volume, dim)
end

@inline _cell_length(volume, ::Val{2}) = sqrt(volume)
@inline _cell_length(volume, ::Val{3}) = volume^(one(volume)/typeof(volume)(3))

# NEW SECTION: face-flux Courant number ½ w Σ|F_f|/V, |U|/Δx for a uniform flow through a uniform cell

# a criterion over face fluxes gives face_flux(c, fID) ≥ 0 and may weight cells by cell_weight(c, cID)
abstract type FluxCourant <: CourantCriterion end
function face_flux end
@inline cell_weight(::FluxCourant, cID) = true

function courant_rate!(rate, c::FluxCourant, model, config)
    (; cells, cell_faces, boundary_cells, boundary_cell_faces_range, boundary_cell_faces) = model.domain
    launch!(_flux_rate!, length(rate), rate, c, cells, cell_faces)
    launch!(_flux_rate_boundary!, length(boundary_cells), rate, c, cells, boundary_cells,
        boundary_cell_faces_range, boundary_cell_faces)
end

@kernel inbounds=true function _flux_rate!(rate, c, cells, cell_faces)
    i = @index(Global)
    flux = zero(eltype(rate))
    for k ∈ cells.faces_range[i]
        flux += face_flux(c, cell_faces[k])
    end
    rate[i] = cell_weight(c, i) * flux / (2 * cells.volume[i])
end

@kernel inbounds=true function _flux_rate_boundary!(rate, c, cells, boundary_cells, ranges, bfaces)
    j = @index(Global)
    cID = boundary_cells[j]
    flux = zero(eltype(rate))
    for k ∈ ranges[j]
        flux += face_flux(c, bfaces[k])
    end
    rate[cID] += cell_weight(c, cID) * flux / (2 * cells.volume[cID])
end

# NEW SECTION: time-step control

# `dt` is the global time step (the time increment under LocalTimeStepping); `rate` holds the cell
# time steps under LTS.
mutable struct TimeStepControl{C<:Tuple,L<:Tuple,A,V<:AbstractVector,TF<:Real,N}
    const criteria::C
    const limits::L
    const mode::A
    const explicit::Bool
    const monitor::Bool
    const rate::V
    dt::TF
    max_rate::NTuple{N,TF}
    courant::NTuple{N,TF}
end

# explicit=true: dt is never held above the stability limit by minShrink, and LTS is allowed;
# monitor=false: no Courant numbers under fixed dt (nothing to adapt, nothing reported);
# dt: the current step, the clock's in a simulation (a rebound run continues it)
function TimeStepControl(criteria::Tuple, model, config; limits::Tuple=(), explicit::Bool=false, monitor::Bool=true,
        dt=host_dt(config.runtime, value_type(model.domain)))
    (; runtime, hardware) = config
    _check_mode(runtime.mode, criteria, limits, explicit)
    TF = value_type(model.domain)
    rate = KernelAbstractions.zeros(hardware.backend, TF, length(model.domain.cells))
    dt = TF(dt)
    zs = map(_ -> zero(TF), criteria)
    ctrl = TimeStepControl(criteria, limits, runtime.mode, explicit, monitor, rate, dt, zs, zs)
    _limit_dt!(ctrl, model, config)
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
checkpoint_state(c::TimeStepControl) = (; c.dt, c.max_rate, c.courant)
function restore_state!(c::TimeStepControl, data::NamedTuple)
    c.dt, c.max_rate, c.courant = data.dt, data.max_rate, data.courant
    nothing
end

time_step(ctrl::TimeStepControl) = ctrl.dt

# the step `dt` (the controller's by default) taken from the clock's time: an adaptive step lands on the clock's
# landing time; ctrl.dt stays the controller's, so the steps after it are not held back by maxGrow
landed_step(ctrl::TimeStepControl, clock, dt=ctrl.dt) = _landed_step(ctrl.mode, dt, clock)
_landed_step(::AdaptiveTimeStepping, dt, clock) = landed(dt, clock)
_landed_step(mode, dt, clock) = dt
courant_numbers(ctrl::TimeStepControl) = ctrl.courant

# step of the explicit update: per cell under LocalTimeStepping, else the global dt
cell_time_step(ctrl::TimeStepControl) = _cell_time_step(ctrl, ctrl.mode)
_cell_time_step(ctrl, ::LocalTimeStepping) = ctrl.rate
_cell_time_step(ctrl, mode) = ctrl.dt

# Courant numbers at the current dt, then the dt of `iteration` from the mode and the limits
function update_time_step!(ctrl::TimeStepControl, model, config, iteration::Integer)
    if ctrl.monitor || !isnothing(ctrl.mode)
        ctrl.max_rate = map(c -> _max_rate!(ctrl.rate, c, model, config), ctrl.criteria)
        ctrl.courant = map(λ -> λ * ctrl.dt, ctrl.max_rate)
    end
    update_dt!(ctrl, ctrl.mode, model, config, iteration)
    _limit_dt!(ctrl, model, config)
    return ctrl
end

function _max_rate!(rate, criterion, model, config)
    courant_rate!(rate, criterion, model, config)
    mesh = model.domain
    return global_max(maximum(owned_cells(rate, mesh)), mesh)
end


update_dt!(ctrl, ::Nothing, model, config, iteration) = nothing
update_dt!(ctrl::TimeStepControl{Tuple{}}, ::AdaptiveTimeStepping, model, config, iteration) = nothing # model limits only

function update_dt!(ctrl, a::AdaptiveTimeStepping, model, config, iteration)
    TF = typeof(ctrl.dt)
    factor = minimum(map((c, Co) -> TF(target_courant(c, a)) / (Co + eps(TF)), ctrl.criteria, ctrl.courant))
    shrink = ctrl.explicit ? zero(TF) : TF(a.minShrink)
    set_time_step!(ctrl, ctrl.dt * clamp(factor, shrink, TF(a.maxGrow)))
end

# cell steps cfl/λ, Courant number ramped from startCo to maxCo
function update_dt!(ctrl, a::LocalTimeStepping, model, config, iteration)
    TF = typeof(ctrl.dt)
    frac = a.ramp > 0 ? min(one(TF), TF(iteration - 1) / TF(a.ramp)) : one(TF)
    cfl = TF(a.startCo + (a.maxCo - a.startCo) * frac)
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
_reduce_dt(::MaxDt, dt_cell, dt_min, mesh) = global_max(maximum(owned_cells(dt_cell, mesh)), mesh)
function _reduce_dt(::MeanDt, dt_cell, dt_min, mesh)
    dt = owned_cells(dt_cell, mesh)
    sums = global_sum([sum(dt), length(dt)], mesh)
    return sums[1] / sums[2]
end

_limit_dt!(ctrl, model, config) = _limit_dt!(ctrl, ctrl.limits, model, config)
_limit_dt!(ctrl, ::Tuple{}, model, config) = nothing
function _limit_dt!(ctrl, limits::Tuple, model, config)
    dt_max = global_min(minimum(map(l -> max_time_step(l, model, config), limits)), model.domain)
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

function time_step_control(s::Bound{<:AbstractAlgorithm})
    limits = (time_step_limits(s)..., map(ModelLimit, reduce((a, m) -> (a..., step_limits(m)...), s.models; init=()))...)
    A = typeof(s.params)
    TimeStepControl(courant_criteria(s), s.region.models, s.region.numerics; limits, explicit=explicit(A),
        monitor=!explicit(A), dt=s.region.clock.dt)
end

# the step after this one, from its Courant numbers and the limits; an explicit algorithm sets its own as a step starts
next_time_step!(s::Bound) = _next_time_step!(s.dt_control, s)
_next_time_step!(::Nothing, s) = nothing
_next_time_step!(c::TimeStepControl, s) = explicit(typeof(s.params)) ||
    update_time_step!(c, s.region.models, s.region.numerics, s.region.clock.step + 1)

step_dt(s::Bound{<:AbstractAlgorithm}) = _step_dt(s.dt_control, s.region.clock)
_step_dt(::Nothing, clock) = nothing
_step_dt(c::TimeStepControl, clock) = landed_step(c, clock)

# NEW SECTION: steady runs

# steady solvers read dt as an iteration counter; a time-stepping mode would be ignored
check_steady_runtime(model, runtime) = _check_steady_runtime(model.time, runtime, model.domain)
_check_steady_runtime(time, runtime, mesh) = nothing
function _check_steady_runtime(::Steady, runtime, mesh)
    isnothing(runtime.mode) || throw(ArgumentError(
        "$(nameof(typeof(runtime.mode))) needs a Transient() model; steady runs take an integer `time_step`"))
    dt = host_dt(runtime, Float64)
    isinteger(dt) || !is_report_rank(mesh) ||
        @warn "Steady run: `time_step=$dt` is only an iteration counter; pass an integer (e.g. 1)"
    return nothing
end

# Today's user API (`run!(model::Physics, config; ...)`) on the driver: the case becomes an internal
# Simulation with an explicit algorithm. Removed with the 0.8.0 cutover.

import XCALibre.Driver: write_output!, update_monitors!, run!
using XCALibre.Solvers: host_dt, save_fields, store_flux!, SIMPLE_MRF, FilmModel, MULTIPHASE, GODUNOV
using XCALibre.Driver: default_algorithm

# NEW SECTION. Output and run-time post-processing of today's cases

# the writer is made after the bind, so a case rejected by `setup` writes nothing
mutable struct LegacyOutput{M,C,P}
    writer::Any
    model::M
    config::C
    postprocess::P
end

function write_output!(o::LegacyOutput, sim)
    c = sim.clock
    o.writer === nothing || save_fields(sim.algorithm, o.writer, c.step, c.time)
    save_postprocessing(o.postprocess, c.step, c.time, o.model.domain, o.writer, o.config.boundaries)
end

struct LegacyMonitors{P,C}
    postprocess::P
    config::C
end

update_monitors!(m::LegacyMonitors, sim) = runtime_postprocessing!(m.postprocess, sim.clock.step,
    sim.runtime.iterations, _monitor_input(sim.algorithm), sim.clock.time, m.config)

# NEW SECTION. Fields of today's Physics, by name

_legacy_fields(model::Physics) = merge(map(_part_fields,
    (model.fluid, model.solid, model.momentum, model.turbulence, model.energy))...)
_part_fields(::Nothing) = (;)
function _part_fields(part)
    names = filter(n -> getproperty(part, n) isa Union{AbstractField,ConstantScalar}, propertynames(part))
    NamedTuple{names}(map(n -> getproperty(part, n), names))
end

# NEW SECTION. Algorithm of today's dispatch

# the default algorithm of the case (energy, then momentum, then fluid), with today's keywords
function _legacy_algorithm(model::Physics; algorithm=nothing, kwargs...)
    algorithm === nothing || return algorithm
    a = something(default_algorithm(model.energy, model.time), default_algorithm(model.momentum, model.time),
        default_algorithm(model.fluid, model.time), Some(nothing))
    a === nothing && throw(ArgumentError("no algorithm on the driver for a " *
        "$(nameof(typeof(model.fluid))) $(nameof(typeof(model.time))) case"))
    _with_keywords(a, values(kwargs))
end
_with_keywords(a::SIMPLE, kw) = _set(get(kw, :consistent, false) ? SIMPLEC() : a, kw)
_with_keywords(a::CSIMPLE, kw) = _set(get(kw, :consistent, false) ? CSIMPLEC() : a, kw)
_with_keywords(a, kw) = _set(a, kw)
function _set(a, kw)
    get(kw, :ncorrectors, 0) == 0 || hasfield(typeof(a), :ncorrectors) || throw(ArgumentError(
        "ncorrectors = $(kw[:ncorrectors]): the $(nameof(typeof(a))) algorithm takes no non-orthogonal correctors"))
    names = filter(∈(fieldnames(typeof(a))), keys(kw))
    isempty(names) ? a : typeof(a).name.wrapper(; (n => (n ∈ names ? kw[n] : getfield(a, n)) for n ∈ fieldnames(typeof(a)))...)
end

# NEW SECTION. Today's results and post-processing input

# today's residual NamedTuple: names and the value of untouched entries
_legacy_residuals(::Bound) = ((), 0)
_legacy_residuals(::Bound{<:Union{SIMPLE,SIMPLEC,SIMPLE_MRF}}) = ((:Ux, :Uy, :Uz, :p), 0)
_legacy_residuals(::Bound{<:FilmModel}) = ((:Ux, :Uy, :Uz, :h), 0)
_legacy_residuals(::Bound{<:Union{PISO,CPISO}}) = ((:Ux, :Uy, :Uz, :p), 1)
_legacy_residuals(::Bound{<:Union{CSIMPLE,CSIMPLEC}}) = ((:Ux, :Uy, :Uz, :p, :e), 1)
_legacy_residuals(::Bound{<:HeatConduction}) = ((:T,), 1)
_legacy_residuals(::Bound{<:MULTIPHASE}) = ((:Ux, :Uy, :Uz, :p_rgh), 1)
_legacy_residuals(::Bound{<:GODUNOV}) = ((:rho, :rhoU, :rhoE), 1)

_legacy_result(solver::Bound, r) = r
_legacy_result(solver::Bound{<:FilmModel}, r) = (U=max.(r.Ux, r.Uy, r.Uz), h=r.h, courant=solver.courant)
# alpha has no equation: today's entry is zero for each step run
_legacy_result(solver::Bound{<:MULTIPHASE}, r) = (Ux=r.Ux, Uy=r.Uy, Uz=r.Uz, p=r.p_rgh,
    alpha=[i <= solver.region.clock.step ? zero(eltype(r.Ux)) : one(eltype(r.Ux)) for i ∈ eachindex(r.Ux)])
# today's tuple: NaN from the first non-finite step on, the residuals relative to the end of the
# Courant ramp (first iteration without local time stepping) and the force history
function _legacy_result(solver::Bound{<:GODUNOV}, r)
    runtime = solver.config.runtime
    iterations = runtime.iterations
    i = findfirst(k -> !all(isfinite(v[k]) for v ∈ r), eachindex(r.rho))
    R = map(v -> (isnothing(i) || (v[i:end] .= NaN); v), r)
    iter0 = runtime.mode isa LocalTimeStepping ? min(runtime.mode.ramp + 1, iterations) : 1
    function rel(v)
        i0 = findfirst(x -> isfinite(x) && x > 0, @view v[iter0:end])
        ref = isnothing(i0) ? one(eltype(v)) : v[iter0 + i0 - 1]
        return v ./ ref
    end
    base = (rho=R.rho, rhoU=R.rhoU, rhoE=R.rhoE,
            rho_rel=rel(R.rho), rhoU_rel=rel(R.rhoU), rhoE_rel=rel(R.rhoE))
    isnothing(solver.forces) ? base : merge(base, (forces=solver.force_log,))
end

# the strain rate today's run-time post-processing receives
const _FLOW = Union{SIMPLE,SIMPLEC,PISO,CSIMPLE,CSIMPLEC,CPISO,SIMPLE_MRF,MULTIPHASE,GODUNOV}
_monitor_input(solver::Bound) = nothing
_monitor_input(solver::Bound{<:_FLOW}) = solver.S

# the face flux of the run, kept on the momentum model for a later run!(model, config) on these fields
_store_flux!(solver::Bound) = nothing
_store_flux!(solver::Bound{<:Union{SIMPLE,SIMPLEC,PISO,CSIMPLE,CSIMPLEC,CPISO,SIMPLE_MRF,MULTIPHASE}}) =
    store_flux!(solver.model.momentum, solver.mdotf)

# NEW SECTION. Simulation of today's case

"""
    Simulation(model::Physics, config::Configuration; output=VTK(), progress=false, kwargs...)

Binds today's case on the driver without running it; `run!(sim)` runs it. The keywords are those of
`run!(model, config; ...)`.
"""
Driver.Simulation(model::Physics, config::Configuration; kwargs...) =
    Driver._launched(() -> _legacy_simulation(model, config; kwargs...), config.hardware) # restart reads and writer set-up launch too

function _legacy_simulation(model, config; output=VTK(), progress::Bool=false,
        petsc_options="", restart=nothing, outer_loops=nothing, kwargs...)
    (; runtime, hardware) = config
    mesh = model.domain
    TF = value_type(mesh)
    _check_keywords(kwargs)
    algorithm = _legacy_algorithm(model; kwargs...)
    transient = model.time isa Transient
    clock = Clock(TF; dt=host_dt(runtime, TF))
    _legacy_restart!(clock, algorithm, model, config, restart, transient)
    passes = something(outer_loops, runtime.control.outer_loops) # cpiso!'s keyword
    region = Region(:main, mesh, clock, _legacy_fields(model), config, model)
    postprocess = convert_time_to_iterations(config.postprocess, model, clock.dt, runtime.iterations)
    options = (; petsc_options, (k => v for (k, v) ∈ pairs(kwargs) if k ∈ SETUP_KEYWORDS)...)
    sim = Simulation(region, algorithm; runtime, options, transient, outer_loops=passes, hardware, progress,
        output=LegacyOutput(nothing, model, config, postprocess),
        monitors=LegacyMonitors(postprocess, config))
    writer = signbit(runtime.write_interval) ? nothing : initialise_writer(output, mesh)
    sim.output.writer = writer
    if _reads_restart(algorithm)
        restart_flux!(mesh, sim.algorithm.mdotf, restart, config)
        restart === nothing || _store_flux!(sim.algorithm) # the first run reuses the read flux, as a continued run its own
        attach_state!(writer, sim.algorithm.mdotf, clock) # restart-complete output
    end
    sim
end

# today's restart (distributed incompressible runs): fields and clock before the bind, which
# reads them, and the face flux after it
_reads_restart(::AbstractAlgorithm) = false
_reads_restart(::Union{SIMPLE,SIMPLEC,PISO}) = true
_legacy_restart!(clock, algorithm, model, config, ::Nothing, transient) = nothing
function _legacy_restart!(clock, algorithm, model, config, restart, transient)
    _reads_restart(algorithm) ||
        throw(ArgumentError("$(nameof(typeof(algorithm))) does not read restart files"))
    clock.step, time = restart_fields!(model.domain, model, restart, config)
    transient && time !== nothing && (clock.time = time)
    clock.dt = host_dt(config.runtime, typeof(clock.dt)) # the restart's step
    nothing
end

# keywords of today's solver functions, beyond those of `Simulation`
# keywords setup reads; the others select or configure the algorithm
const SETUP_KEYWORDS = (:transpose_stress, :forces)
const SOLVER_KEYWORDS = (:algorithm, :ncorrectors, :pref, :inner_loops, :consistent, :transpose_stress, :forces)

function _check_keywords(kwargs)
    for k ∈ keys(kwargs)
        k ∈ SOLVER_KEYWORDS || throw(ArgumentError("run!: unknown keyword `$k`; the keywords are " *
            join(("output", "progress", "petsc_options", "restart", "outer_loops", SOLVER_KEYWORDS...), ", ")))
    end
end

# today's residual tuple: one entry per iteration, untouched entries at the solver's fill value
function legacy_tuple(sim)
    names, fill_value = _legacy_residuals(sim.algorithm)
    TF = typeof(sim.clock.time)
    n = sim.runtime.iterations
    vals = map(names) do name
        v = fill(TF(fill_value), n)
        if haskey(sim.log, name)
            s = sim.log.series[name]
            for (i, step) ∈ enumerate(s.step)
                step <= n && (v[step] = s.initial_residual[i])
            end
        elseif name === :Uz && haskey(sim.log, :Ux) # a 2D mesh solves no z component: today's zero
            foreach(step -> step <= n && (v[step] = zero(TF)), sim.log.series[:Ux].step)
        end
        v
    end
    _legacy_result(sim.algorithm, NamedTuple{names}(vals))
end

function _legacy_run!(model, config; output=VTK(), progress=true, kwargs...)
    sim = Simulation(model, config; output, progress, kwargs...)
    try
        run!(sim)
    finally
        _store_flux!(sim.algorithm)
    end
    legacy_tuple(sim)
end

run!(model::Physics, config; kwargs...) = _legacy_run!(model, config; kwargs...)

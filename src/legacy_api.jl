# Today's user API (`run!(model::Physics, config; ...)`) on the driver: the case becomes an internal
# Simulation with an explicit algorithm. Removed with the 0.8.0 cutover.

import XCALibre.Driver: run!
using XCALibre.Solvers: host_dt, store_flux!, continues_run, SIMPLE_MRF, FilmPISO, VOFPISO, Godunov
using XCALibre.Driver: default_algorithm, Output, accepts, built_on, writes
using XCALibre.Simulate: output!, field_units
using XCALibre.ModelFramework: Declared, fields, params

# NEW SECTION. Today's Physics keywords as flow, material and parts

using XCALibre.ModelPhysics: Fluid, Solid, Momentum, Viscosity, Incompressible_MRF, SupersonicFlow, Multiphase,
    Uniform, NonUniform, Phase, ConstEos, ConstMu, Gravity, Mixture, LegacyVOF, ConstantViscosity, SutherlandViscosity,
    RANS, LES, Energy, declare

# the algorithm a 0.7 part selected (Godunov, SIMPLE_MRF, VOFPISO with cAlpha), by the identity of the flow's U
const _LEGACY_ALGORITHM = Tuple{WeakRef,Any}[]

function ModelPhysics.legacy_physics(; time, domain, flow, material, turbulence, energy, sources, models,
        fluid=nothing, solid=nothing, momentum=nothing)
    flow, material, sources, algorithm = _flow_material(fluid, solid, momentum, flow, material, sources)
    energy = ModelPhysics.legacy_part(energy)
    fluid isa Fluid{SupersonicFlow} && energy isa SensibleEnthalpy && (energy = TotalEnergy())
    turbulence = ModelPhysics.legacy_part(turbulence)
    turbulence === nothing || ModelPhysics.check_time_model(time, turbulence)
    model = declare(Physics(time, flow, material, turbulence, energy, sources, Tuple(models), domain))
    algorithm === nothing || push!(_LEGACY_ALGORITHM, (WeakRef(model.flow.U.x.values), algorithm))
    ModelPhysics.remember_mesh!(domain, ModelPhysics.physics_fields(model))
    model
end




_flow_material(::Nothing, ::Nothing, ::Nothing, flow, material, sources) = (flow, material, sources, nothing)
_flow_material(f::Fluid, ::Nothing, ::Nothing, flow, material, sources) = (_flow(f)..., sources, nothing)
_flow_material(f::Fluid{Incompressible_MRF}, ::Nothing, ::Nothing, flow, material, sources) =
    (Incompressible(), Newtonian(; f.args.nu, f.args.rho), (; sources..., U=(f.args.refFrames,)), SIMPLE_MRF())
_flow_material(f::Fluid{SupersonicFlow}, ::Nothing, ::Nothing, flow, material, sources) = (_flow(f)..., sources, Godunov())
function _flow_material(f::Fluid{Multiphase}, ::Nothing, ::Nothing, flow, material, sources)
    (; phases, model, gravity) = f.args
    sigma = model isa LegacyVOF ? model.sigma : 0.0
    mix = TwoPhaseMixture(; sigma, phase1=_phase(phases[1]), phase2=_phase(phases[2]))
    flow = model isa Mixture ? DriftFlux(; model.diameter, gravity=gravity.g) : VOF(; gravity=gravity.g)
    (flow, mix, sources, VOFPISO(; cAlpha=model isa LegacyVOF ? model.cAlpha : 0.0))
end
_flow_material(f::Fluid, ::Nothing, m::Momentum{EFM}, flow, material, sources) = (EFM(; sigma=m.args.σ, beta=m.args.β,
    theta_m=m.args.θm, m.args.gravity, m.args.h_crit, m.args.h_floor, m.args.capillary_dt, m.args.wetting_mode),
    _flow(f)[2], sources, nothing)
_flow_material(::Nothing, s::Solid, ::Nothing, flow, material, sources) = (nothing, _solid(s), sources, nothing)

_flow(f::Fluid{Incompressible}) = (Incompressible(), Newtonian(; f.args.nu, f.args.rho))
_flow(f::Fluid{T}) where T<:Union{WeaklyCompressible,Compressible} = (T(), _gas(f.args))
_flow(f::Fluid{SupersonicFlow}) = (Compressible(), _gas(f.args))
_gas(a) = IdealGas(; a.cp, a.gamma, _viscosity(a.nu)..., kappa=PrandtlNumber(a.Pr))
_viscosity(nu::Real) = (; nu)
_viscosity(nu::Viscosity{ConstantViscosity}) = (; nu=nu.args.nu)
_viscosity(nu::Viscosity{SutherlandViscosity}) = (; mu=Sutherland(nu.args.mu_ref, nu.args.T_ref, nu.args.S))
_phase(p::Phase{<:ConstEos,<:ConstMu}) = Newtonian(; mu=p.mu.mu, rho=p.rho.rho)
_solid(s::Solid{Uniform}) = ConductingSolid(; s.args.rho, s.args.cp, kappa=s.args.k)
function _solid(s::Solid{NonUniform})
    (; material, rho, k, cp) = s.args
    material === nothing || ((k, cp) = ModelPhysics.material_coefficients(material))
    ConductingSolid(; rho, cp, kappa=k)
end

_legacy_algorithm_of(model) = (i = findfirst(e -> e[1].value === model.flow.U.x.values, _LEGACY_ALGORITHM);
    i === nothing ? nothing : _LEGACY_ALGORITHM[i][2])
_legacy_algorithm_of(model::Physics{<:Any,Nothing}) = nothing

# 0.7 scripts read `model.momentum.U`, `model.fluid.nu`, `model.solid`
function Base.getproperty(m::Physics, s::Symbol)
    s === :momentum && return getfield(m, :flow)
    s === :fluid && params(getfield(m, :flow)) isa AbstractMultiphase && # 0.7 multiphase fluids held alpha and p_rgh
        return merge(getfield(getfield(m, :material), :fields), getfield(getfield(m, :flow), :fields))
    s ∈ (:fluid, :solid) && return getfield(m, :material)
    s === :boundary_info && return boundary_map(getfield(m, :domain))
    getfield(m, s)
end

# NEW SECTION. Run-time post-processing of today's cases

# today's `postprocess`: nothing, one object or a vector
_legacy_monitors(::Nothing, a...) = ()
_legacy_monitors(m, a...) = (_legacy_monitor(m, a...),)
_legacy_monitors(ms::AbstractVector, a...) = Tuple(_legacy_monitor(m, a...) for m ∈ ms)

# today's bare numbers mean flow time when transient, iterations when steady; a field object becomes its name
const _WINDOWED = Union{FieldAverage,FieldRMS,ReynoldsStress,Qcriterion,Probe}
_legacy_monitor(m, transient, iterations, fields=(;)) = m
function _legacy_monitor(m::_WINDOWED, transient, iterations, fields=(;))
    typed = any(f -> getfield(m, f) isa Union{AtIteration,AtTime,Iterations,TimeInterval}, (:start, :stop, :every))
    start, stop, every = typed ? (m.start, m.stop, m.every) : transient ? _time_window(m) : _iteration_window(m, iterations)
    w = (; start, stop, every, field=_field_name(m.field, fields))
    typeof(m).name.wrapper((get(w, f, getfield(m, f)) for f ∈ fieldnames(typeof(m)))...)
end

_field_name(name::Symbol, fields) = name
function _field_name(φ, fields)
    i = findfirst(f -> f === φ, fields)
    i === nothing && throw(ArgumentError("a monitor's field is not a field of the model: give a field of the model or its name"))
    i
end

function _time_window(m)
    m.start === nothing || m.start >= 0 || throw(ArgumentError("Start must be a value ≥ 0 (got $(m.start))"))
    m.stop === nothing || m.stop >= 0 || throw(ArgumentError("stop must be ≥ 0 (got $(m.stop))"))
    m.every === nothing || m.every > 0 || throw(ArgumentError("update interval must be > 0 (got $(m.every))"))
    m.start === nothing || m.stop === nothing || m.stop >= m.start ||
        throw(ArgumentError("stop ($(m.stop)) must be ≥ start ($(m.start))"))
    _maybe(AtTime, m.start), _maybe(AtTime, m.stop), m.every === nothing ? Iterations(1) : TimeInterval(m.every)
end
_maybe(T, x) = x === nothing ? nothing : T(x)

function _iteration_window(m, iterations)
    for (f, what) ∈ ((:start, "start"), (:stop, "stop"), (:every, "update_interval"))
        v = getfield(m, f)
        v === nothing || v isa Integer || throw(ArgumentError(
            "For steady runs, $what must be specified in iterations and therefore be an integer (got $v)"))
        v === nothing || v >= 1 || throw(ArgumentError("$what must be ≥1 (got $v)"))
    end
    start, stop, every = something(m.start, 1), something(m.stop, iterations), something(m.every, 1)
    stop >= start || throw(ArgumentError("stop iteration needs to be ≥ start  (got start = $start, stop = $stop)"))
    stop <= iterations || throw(ArgumentError("stop ($stop) must be ≤ iterations ($iterations)"))
    AtIteration(start), AtIteration(stop), Iterations(every)
end

# NEW SECTION. Fields of today's Physics, by name

_legacy_fields(model::Physics) = ModelPhysics.physics_fields(model)

# NEW SECTION. Meshes of today's fields, for the calls of 0.7.x that take no mesh

# keyed by the identity of each values array of a field (a component too): a WeakKeyDict would hash and compare
# arrays by content
const _FIELD_MESHES = Tuple{WeakRef,Any}[]
_arrays(a::AbstractArray) = (a,)
_arrays(::Union{Number,Symbol,Type,Function}) = ()
_arrays(φ) = mapreduce(i -> _arrays(getfield(φ, i)), (a, b) -> (a..., b...), 1:nfields(φ); init=())

function ModelPhysics.remember_mesh!(mesh, fields)
    keys = mapreduce(_arrays, (a, b) -> (a..., b...), values(fields); init=())
    filter!(((r, _),) -> r.value !== nothing && !any(k -> k === r.value, keys), _FIELD_MESHES)
    foreach(k -> push!(_FIELD_MESHES, (WeakRef(k), mesh)), keys)
end

function _legacy_mesh(φ)
    ks = _arrays(φ)
    for (r, m) ∈ _FIELD_MESHES
        any(k -> r.value === k, ks) && return m
    end
    throw(ArgumentError("this call needs the mesh of a field of a Physics model; pass the mesh or region first"))
end

Fields.initialise!(φ::Union{ScalarField,VectorField}, f::Function) = initialise!(_legacy_mesh(φ), φ, f)
Calculate.volume_integral(φ::AbstractField, ::Configuration) = volume_integral(_legacy_mesh(φ), φ)
Calculate.volume_average(φ::AbstractField, ::Configuration) = volume_average(_legacy_mesh(φ), φ)
Calculate.weighted_volume_integral(φ::AbstractField, w::Function, ::Configuration) =
    weighted_volume_integral(_legacy_mesh(φ), φ, w)

function Postprocess.boundary_average(patch::Symbol, field, fieldBCs, config; time=0)
    mesh = _legacy_mesh(field)
    faceField = field isa VectorField ? FaceVectorField(mesh) : FaceScalarField(mesh)
    region = Region(:main, mesh, Clock(value_type(mesh); time), (;), config, nothing)
    Postprocess._surface_average((; φ=field, φf=faceField, bcs=fieldBCs), region, patch, Area())
end

function Postprocess.stress_tensor(U, ν, νt, config; time=0)
    mesh = _legacy_mesh(U)
    gradU = Grad(U; mesh, scheme=Midpoint(), bcs=config.boundaries.U, clock=Clock(value_type(mesh); time))
    gradUT = transpose(gradU)
    grad!(gradU)
    nueff = ScalarField(mesh)
    nueff.values .= ν .+ νt.values
    Reff = TensorField(mesh)
    for i ∈ eachindex(Reff)
        Reff[i] = -nueff[i].*(gradU[i] .+ gradUT[i])
    end
    return Reff
end

# NEW SECTION. Fields of today's Physics written with the results

# what the removed save_output methods wrote, in their order, until models declare their output (7a)
_legacy_output(m::Physics) = (_part_output(m)..., Iterators.flatten(map(_declared_output, m.models))...)
_declared_output(d::Declared) = (n => getproperty(d, n) for (n, s) ∈ pairs(fields(d.params)) if s isa FieldSpec && s.output)
function _part_output(m::Physics)
    m.flow === nothing && m.material === nothing && return ()
    m.energy isa Declared{<:Conduction} && return (:T => m.energy.T,)
    params(m.flow) isa EFM && return (:U => m.flow.U, :h => m.flow.h) # the film algorithm adds w
    (:U => m.flow.U, :p => m.flow.p, _legacy_output(m.turbulence, m)...)
end
_gas(m::Physics) = params(m.flow) isa AbstractCompressible
_thermo(m) = _gas(m) ? (:rho => m.material.rho, :T => m.energy.T) : ()
_legacy_output(t::Declared, m) = _legacy_output(t.params, t, m)
_legacy_output(::Laminar, t, m) = m.energy !== nothing ? _thermo(m) :
    params(m.flow) isa AbstractMultiphase ? (:alpha => m.flow.alpha, :rho => m.material.rho, :p_rgh => m.flow.p_rgh) : ()
_legacy_output(::KOmega, t, m) = (_thermo(m)..., :k => t.k, :omega => t.omega, :nut => t.nut)
_legacy_output(::KOmegaSST, t, m) = (_thermo(m)..., :k => t.k, :omega => t.omega, :nut => t.nut, :y => t.y)
_legacy_output(::KOmegaLKE, t, m) = (:k => t.k, :omega => t.omega, :kl => t.kl, :nut => t.nut, :y => t.y)
_legacy_output(::KEquation, t, m) = (:k => t.k, :nut => t.nut, (_gas(m) ? (:T => m.energy.T,) : ())...)
# today's LES output names the temperature `he` outside supersonic flow
_legacy_output(::Union{Smagorinsky,WALE}, t, m) = (:nut => t.nut, (params(m.flow) isa Incompressible ? () :
    ((params(m.energy) isa TotalEnergy ? :T : :he) => m.energy.T, :rho => m.material.rho))...)

# NEW SECTION. Algorithm of today's dispatch

# the default algorithm of the case, asked of the parts in order (flow: today's momentum then fluid; energy;
# then ModelLoop for models), with today's keywords
function _legacy_algorithm(model::Physics; algorithm=nothing, kwargs...)
    algorithm isa VOFPISO && _legacy_algorithm_of(model) isa VOFPISO && # the cAlpha of today's VOF(...)
        return VOFPISO(; algorithm.pref, algorithm.inner_loops, algorithm.ncorrectors, _legacy_algorithm_of(model).cAlpha)
    algorithm === nothing || return algorithm
    a = something(_legacy_algorithm_of(model), default_algorithm(model), Some(nothing))
    a === nothing && throw(ArgumentError("no algorithm on the driver for a " *
        "$(nameof(typeof(params(model.flow)))) $(nameof(typeof(model.time))) case"))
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
_legacy_residuals(::Bound{<:FilmPISO}) = ((:Ux, :Uy, :Uz, :h), 0)
_legacy_residuals(::Bound{<:Union{PISO,CPISO}}) = ((:Ux, :Uy, :Uz, :p), 1)
_legacy_residuals(::Bound{<:Union{CSIMPLE,CSIMPLEC}}) = ((:Ux, :Uy, :Uz, :p, :e), 1)
_legacy_residuals(::Bound{<:HeatConduction}) = ((:T,), 1)
_legacy_residuals(::Bound{<:VOFPISO}) = ((:Ux, :Uy, :Uz, :p_rgh), 1)
_legacy_residuals(::Bound{<:Godunov}) = ((:rho, :rhoU, :rhoE), 1)

_legacy_result(solver::Bound, r) = r
_legacy_result(solver::Bound{<:FilmPISO}, r) = (U=max.(r.Ux, r.Uy, r.Uz), h=r.h, courant=solver.courant)
# alpha has no equation: today's entry is zero for each step run
_legacy_result(solver::Bound{<:VOFPISO}, r) = (Ux=r.Ux, Uy=r.Uy, Uz=r.Uz, p=r.p_rgh,
    alpha=[i <= solver.region.clock.step ? zero(eltype(r.Ux)) : one(eltype(r.Ux)) for i ∈ eachindex(r.Ux)])
# today's tuple: NaN from the first non-finite step on, the residuals relative to the end of the
# Courant ramp (first iteration without local time stepping) and the force history
function _legacy_result(solver::Bound{<:Godunov}, r)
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

# the face flux of the run, kept on the momentum model for a later run!(model, config) on these fields
_store_flux!(solver::Bound) = nothing
_store_flux!(solver::Bound{<:Union{SIMPLE,SIMPLEC,PISO,CSIMPLE,CSIMPLEC,CPISO,SIMPLE_MRF,VOFPISO}}) =
    store_flux!(solver.model.flow, solver.mdotf)

# NEW SECTION. Simulation of today's case

"""
    Simulation(model::Physics, config::Configuration; output=VTK(), progress=false, kwargs...)

Binds today's case on the driver without running it; `run!(sim)` runs it. The keywords are those of
`run!(model, config; ...)`.
"""
Driver.Simulation(model::Physics, config::Configuration; kwargs...) =
    Driver._launched(() -> _legacy_simulation(model, config; kwargs...), config.hardware) # restart reads and writer set-up launch too

function _legacy_simulation(model, config; output=VTK(), progress::Bool=false,
        petsc_options="", restart=nothing, checkpoint=nothing, outer_loops=nothing, kwargs...)
    (; runtime, hardware) = config
    model = declare(model)
    mesh = model.domain
    TF = value_type(mesh)
    _check_keywords(kwargs)
    check_physics(model)
    algorithm = _legacy_algorithm(model; kwargs...)
    check_algorithm(model, algorithm)
    transient = model.time isa Transient
    clock = Clock(TF; dt=host_dt(runtime, TF))
    passes = something(outer_loops, runtime.control.outer_loops) # cpiso!'s keyword
    region = Region(:main, mesh, clock, _legacy_fields(model), _region_numerics(config), model)
    model.flow === nothing || for (n, spec) ∈ pairs(fields(params(model.flow))) # the flow is no region model yet
        region.declarations[n] = spec
    end
    (output isa Output || !signbit(runtime.write_interval)) &&
        foreach(((name, field),) -> output!(region, name, field), _legacy_output(model))
    monitors = _legacy_monitors(config.postprocess, transient, runtime.iterations, region.fields)
    options = (; petsc_options, (k => v for (k, v) ∈ pairs(kwargs) if k ∈ SETUP_KEYWORDS)...)
    writer = _legacy_writer(output, runtime.write_interval)
    sim = Simulation(region, algorithm; runtime, options, transient, outer_loops=passes, hardware, progress,
        output=writer, monitors, checkpoint, restart, overwrite=writer !== nothing && continues_run(model.flow, mesh))
    _writes_flux(sim.algorithm) && sim.output !== nothing &&
        attach_state!(sim.output.writer, sim.algorithm.mdotf, clock; units=field_units(region, :mdotf)) # output that is a restart source
    sim
end

# the region's numerics leave out what the driver alone reads (monitors, stop rules): changing them reuses the
# compiled solver
_region_numerics(c::Configuration) =
    Configuration(c.schemes, c.solvers, _region_numerics(c.runtime), c.hardware, c.boundaries, nothing)
_region_numerics(r::Runtime) = Runtime(r.iterations, r.dt, r.write_interval, r.mode, nothing)

# today's write_interval: -1 writes nothing, 0 the final state only
_legacy_writer(format, wi) = signbit(wi) ? nothing : Output(; format, every=wi > 0 ? Iterations(wi) : nothing)
_legacy_writer(o::Output, wi) = o # internal until Simulation takes Output (0.8.0)

_writes_flux(solver::Bound) = false
_writes_flux(solver::Bound{<:Union{SIMPLE,SIMPLEC,PISO}}) = true

# keywords of today's solver functions, beyond those of `Simulation`
# keywords setup reads; the others select or configure the algorithm
const SETUP_KEYWORDS = (:transpose_stress, :forces)
const SOLVER_KEYWORDS = (:algorithm, :ncorrectors, :pref, :inner_loops, :consistent, :transpose_stress, :forces)

function _check_keywords(kwargs)
    for k ∈ keys(kwargs)
        k ∈ SOLVER_KEYWORDS || throw(ArgumentError("run!: unknown keyword `$k`; the keywords are " *
            join(("output", "progress", "petsc_options", "restart", "checkpoint", "outer_loops", SOLVER_KEYWORDS...), ", ")))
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

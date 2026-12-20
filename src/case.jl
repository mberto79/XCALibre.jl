using XCALibre.ModelFramework: UNIT_BIND, UnitBind, units, warn_mixed_temperatures
using ScopedValues: with
using XCALibre.Driver: host_dt, default_algorithm, Output, accepts, built_on, writes
using XCALibre.Simulate: output!, field_units, Region, Clock
using XCALibre.ModelFramework: Declared, fields, params
using XCALibre.ModelPhysics: declare

# NEW SECTION: bind checks of the parts of Physics (section 12.1), each error listing the valid choices

const _GIVES_T = "SensibleEnthalpy() or InternalEnergy() (TotalEnergy() with Godunov())"

"""
    check_physics(physics)

Checks the parts of `physics` against each other: a missing or mismatched part is an `ArgumentError` that
lists the valid choices.
"""
function check_physics(m::Physics)
    flow, mat, e = params(m.flow), params(m.material), params(m.energy)
    ModelPhysics.check_time_model(m.time, params(m.turbulence))
    m.turbulence === nothing || params(m.turbulence) isa Laminar || flow !== nothing ||
        _refuse("a turbulence model needs a flow: give `flow = Incompressible()` or another flow")
    flow !== nothing && mat === nothing &&
        _refuse("$(nameof(typeof(flow))) reads the properties of a material: give `material = $(_material_hint(flow))`")
    flow isa AbstractCompressible && !(mat isa IdealGas) &&
        _refuse("a $(nameof(typeof(flow)))() flow needs a material with an equation of state: give `material = IdealGas(...)`")
    flow isa AbstractMultiphase && !(mat isa TwoPhaseMixture) &&
        _refuse("a $(nameof(typeof(flow))) flow needs two phases: give `material = TwoPhaseMixture(...)`")
    ModelPhysics.compressible(flow) && !(e isa Union{SensibleEnthalpy,InternalEnergy,TotalEnergy}) &&
        _refuse("a $(nameof(typeof(flow)))() flow needs an energy model that gives T: $_GIVES_T")
    flow isa EFM && e !== nothing &&
        _refuse("a film flow (EFM) has no film energy model yet: give `energy = Isothermal()`")
    e isa Conduction && !(mat isa ConductingSolid) &&
        _refuse("Conduction() needs rho, cp and kappa from a material: give `material = ConductingSolid(...)`")
    mat isa IdealGas{<:Any,<:Any,<:Sutherland} && e === nothing &&
        _refuse("Sutherland(...) reads T: give an energy model, $_GIVES_T")
    nothing
end

"""
    check_algorithm(physics, algorithm)

Checks that `algorithm` solves the part of `physics` it is built on and takes its energy model.
"""
function check_algorithm(m::Physics, algorithm)
    A = typeof(algorithm)
    part = _algorithm_part(m, Val(built_on(A)))
    e, total = params(m.energy), :rhoE ∈ writes(A)
    e isa TotalEnergy && !total && _refuse("TotalEnergy() is advanced by an algorithm that writes rhoE: use " *
        join(("$(nameof(B))()" for B ∈ components().algorithms if :rhoE ∈ writes(B)), " or ") *
        "; $(nameof(A)) takes SensibleEnthalpy() or InternalEnergy()")
    total && !(e isa TotalEnergy) && _refuse("$(nameof(A)) advances the total energy: give `energy = TotalEnergy()`")
    accepts(A, part) && return nothing
    valid = ["$(nameof(B))()" for B ∈ components().algorithms if built_on(B) === built_on(A) && accepts(B, part)]
    _refuse("$(nameof(A)) does not solve the $(nameof(typeof(part))) $(built_on(A)) part: " *
        (isempty(valid) ? "no algorithm on the driver does" : "use " * join(valid, " or ")))
end
_refuse(msg) = throw(ArgumentError(msg))
_algorithm_part(m, ::Val{part}) where part = part ∈ (:flow, :energy) ? params(getfield(m, part)) : nothing
_material_hint(::AbstractCompressible) = "IdealGas(...)"
_material_hint(::AbstractMultiphase) = "TwoPhaseMixture(...)"
_material_hint(flow) = "Newtonian(...)"

# NEW SECTION: the Simulation of a Physics

"""
    Simulation(model::Physics, config::Configuration; runtime, output=Output(), monitors=(), checkpoint=nothing,
        restart=nothing, directory=pwd(), backend=nothing, workgroup=nothing, progress=false, overwrite=false,
    strict_units=false)

Binds the case: creates the fields of every part of `model` on its mesh, applies `config.initial`, binds the
boundary conditions and sets up the algorithm (`config.algorithm`, or `default_algorithm(model)`); `run!(sim)`
runs it, `sim[:U]` reads a field. `runtime` is a `Runtime`; `output` an `Output` or `nothing`; `monitors` a
collection of monitors; `checkpoint` a `Checkpoint`; `restart` `LatestCheckpoint()` or a checkpoint directory.
The backend is the mesh's: `backend=CPU(static=true)` and `workgroup` override it. Inputs given as
quantities (`using Unitful`) are converted to SI here, boundary and initial values in the dimension of their field;
`strict_units=true` makes a bare number for an input with a dimension an error (zero allowed, but for an absolute
temperature).
"""
function Driver.Simulation(model::Physics, config::Configuration; runtime=nothing, output=Output(), monitors=(), checkpoint=nothing,
        restart=nothing, directory=pwd(), backend=nothing, workgroup=nothing, progress=false, overwrite=false,
        petsc_options="", strict_units=false)
    config.runtime === nothing || throw(ArgumentError(
        "Configuration takes no runtime: give it to the simulation, `Simulation(model, config; runtime=Runtime(...))`"))
    runtime === nothing && throw(ArgumentError("give the run settings, `Simulation(model, config; runtime=Runtime(...))`"))
    config.hardware === nothing || throw(ArgumentError(
        "Configuration takes no hardware: put the mesh on the backend, `Physics(; domain=adapt(backend, mesh), ...)`, and give `Simulation(model, config; workgroup)`"))
    mesh = model.domain
    hardware = Simulate.Hardware(backend=backend === nothing ? Mesh._get_backend(mesh) : backend, workgroup=something(workgroup, AutoTune()))
    time = something(config.time, default_time(model.time))
    case = Configuration(; config.algorithm, config.schemes, config.solvers, config.boundaries, config.initial, time)
    Driver._launched(hardware) do
        case_simulation(model, case; runtime, hardware, output, monitors, checkpoint, restart, directory, progress,
            overwrite, options=(; petsc_options), strict_units)
    end
end

default_time(::Transient) = Euler()
default_time(::Steady) = SteadyState()

# the simulation of a case: its inputs in SI, the parts declared and bound, its initial values applied, its algorithm
# set up
function case_simulation(model, case; runtime, hardware, output, monitors, checkpoint, restart, directory=pwd(),
        progress=false, overwrite=false, options=(;), outer_loops=nothing, written=nothing, strict_units=false)
    with(UNIT_BIND => UnitBind(strict_units)) do
        model = declare(model)
        merge!(UNIT_BIND[].fields, _field_units(model))
        runtime, output, monitors, checkpoint, algorithm = map((runtime, output, monitors, checkpoint, case.algorithm),
            ("`runtime`", "`output`", "the monitors", "`checkpoint`", "the algorithm")) do x, n
            to_si(x, nothing, n)
        end
        check_physics(model)
        algorithm = something(algorithm, default_algorithm(model), Some(nothing))
        model = _bind_sources(model)
        algorithm === nothing && throw(ArgumentError("no algorithm solves a $(nameof(typeof(params(model.flow)))) " *
            "$(nameof(typeof(model.time))) case: give `Configuration(algorithm=...)`"))
        check_algorithm(model, algorithm)
        mesh = model.domain
        TF = value_type(mesh)
        transient = model.time isa Transient
        # the initial values (user functions) stay out of the region's type: each would compile the run again
        numerics = Configuration(; algorithm, schemes=with_time(case.schemes, case.time), case.solvers,
            boundaries=_bind_boundaries(case.boundaries, model), case.time,
            runtime=_region_runtime(runtime), hardware)
        fields = ModelPhysics.physics_fields(model)
        region = Region(:main, mesh, Clock(TF; dt=host_dt(runtime, TF)), fields, numerics, model)
        model.flow === nothing || for (n, spec) ∈ pairs(ModelFramework.fields(params(model.flow))) # the flow is no region model yet
            region.declarations[n] = spec
        end
        _initial!(region, case.initial)
        output === nothing || foreach(((n, f),) -> output!(region, n, f), something(written, _written(model)))
        sim = Simulation(region, algorithm; runtime, options, transient, hardware, progress, output, monitors, checkpoint,
            restart, overwrite, directory, outer_loops=something(outer_loops, runtime.control.outer_loops))
        _writes_flux(sim.algorithm) && sim.output !== nothing && # output that is a restart source
            attach_state!(sim.output.writer, sim.algorithm.mdotf, region.clock; units=field_units(region, :mdotf))
        warn_mixed_temperatures()
        sim
    end
end

# the run settings the region's numerics hold: the stop rules stay with the driver, so changing them reuses the
# compiled solver
_region_runtime(r::Runtime) = Runtime(r.iterations, r.dt, r.write_interval, r.mode, nothing)

_writes_flux(solver::Bound) = false
_writes_flux(solver::Bound{<:Union{SIMPLE,SIMPLEC,PISO}}) = true

# the fields each part marks for output
_written(m::Physics) = Iterators.flatten(map(_declared_output, (m.flow, m.material, m.turbulence, m.energy, m.models...)))
_declared_output(::Nothing) = ()
_declared_output(d::Declared) =
    (n => getproperty(d, n) for (n, s) ∈ pairs(ModelFramework.fields(d.params)) if s isa FieldSpec && s.output)
_declared_output(m) = ()

# NEW SECTION: numerics bound to the mesh

# `Configuration(time=...)` gives every field its time scheme
with_time(schemes::NamedTuple, time) = map(s -> with_time(s, time), schemes)
with_time(s::Schemes, time) = Schemes(time, s.divergence, s.laplacian, s.gradient, s.limiter)
with_time(s, time) = s # the schemes of a density-based algorithm (Godunov) have no time scheme

# the conditions of each field on the patches of the mesh, periodic pairs made into their two coupled patches,
# each bound to the parts it reads
function _bind_boundaries(boundaries, m::Physics)
    pairs = Dict{PeriodicPair,Tuple}()
    expand(p::PeriodicPair) = get!(() -> periodic_pair(p, m.domain), pairs, p)
    expand(bc) = (bc,)
    dims = UNIT_BIND[].fields
    in_si(n, bcs::AbstractVector) = [to_si(bc, get(dims, n, nothing), "the condition of `$n`$(_on(bc))") for bc ∈ bcs]
    in_si(n, bcs::Tuple) = bcs
    bcs = Discretise.bind_patches(map(bcs -> _expanded(expand, bcs), NamedTuple{keys(boundaries)}(map(in_si, keys(boundaries),
        values(boundaries)))), m.domain)
    NamedTuple{keys(bcs)}(map(n -> map(bc -> bind_parts(bc, n, m), bcs[n]), keys(bcs)))
end
bind_parts(bc, name, m) = bc
bind_parts(bc::FixedTemperature, name, m) =
    name === ModelPhysics.energy_variable(params(m.energy)) ? FixedTemperature(bc.patch, bc.value, params(m.energy)) : bc
_expanded(expand, bcs::AbstractVector) = [bc for b ∈ bcs for bc ∈ expand(b)]
_expanded(expand, bcs::Tuple) = bcs # bound already
_on(bc) = hasproperty(bc, :patch) ? " on $(repr(bc.patch))" : ""

# the dimension of each field the parts of a declared model own, by name
_field_units(m::Physics) = Dict(n => s.units for part ∈ (m.flow, m.material, m.turbulence, m.energy, m.models...)
    if part isa Declared for (n, s) ∈ pairs(ModelFramework.fields(part.params)) if s isa FieldSpec && s.units isa SI.Dimension)

# the sources of each field bound to the mesh: rotating zones become the frames of the MRF algorithm
_bind_sources(m::Physics) = Physics(m.time, m.flow, m.material, m.turbulence, m.energy,
    map(s -> _bind_source(s, m.domain), m.sources), m.models, m.domain)
_bind_source(zones::Tuple{RotatingZone,Vararg{RotatingZone}}, mesh) = (ReferenceFrames.rotating_frames(zones, mesh),)
_bind_source(s, mesh) = s

# NEW SECTION: initial values

function _initial!(region, initial)
    for n ∈ keys(initial)
        haskey(region.fields, n) || throw(ArgumentError("initial value of `$n`, which the case does not have: it has " *
            join(keys(region.fields), ", ")))
    end
    haskey(initial, :he) && throw(ArgumentError("give the initial temperature, `initial = (T = ...,)`: the energy " *
        "model fills `he` from it"))
    # the bind knows every part's fields; after it, the region does
    initial = map(n -> to_si(initial[n], get(UNIT_BIND[].fields, n, field_units(region, n)), "the initial value of `$n`"),
        NamedTuple{keys(initial)}(keys(initial)))
    union!(region.given, keys(initial))
    foreach(((n, v),) -> _initial_value!(n, v, region), pairs(initial)) # potential flow reads the others: they come first
    foreach(((n, v),) -> v isa PotentialFlow && _potential_flow!(n, v, region), pairs(initial))
end
function _initial!(region, from::FromSimulation)
    source = from.sim.region.fields
    foreach(n -> haskey(source, n) && (push!(region.given, n); _copy_state!(n, region.fields[n], source[n])), keys(region.fields))
end
function _initial!(region, from::FromFile)
    read = _read_initial!(region, from, collect(pairs(region.fields)))
    isempty(read) && throw(ArgumentError("FromFile: $(from.dir) holds none of the fields " * join(keys(region.fields), ", ")))
    union!(region.given, first.(read))
end
_initial_value!(n, v::FromFile, region) =
    isempty(_read_initial!(region, v, [n => region.fields[n]])) && throw(ArgumentError("FromFile: $(v.dir) has no file `$n`"))

# the cell fields of `fields` the time directory holds, ghosts exchanged; a decomposed run reads its processor part
function _read_initial!(region, from, fields)
    m = Simulate.region_mesh(region)
    mine, _ = Driver.checkpoint_parts(m)
    d = rstrip(normpath(from.dir), '/')
    dir = isempty(mine) ? d : joinpath(dirname(d), mine, basename(d))
    isdir(dir) || throw(ArgumentError("FromFile: no directory $dir"))
    read = try
        IOFormats.read_foam_fields!(dir, fields, IOFormats.FoamLayout(m); cell=true)
    catch e
        throw(ArgumentError("FromFile: " * sprint(showerror, e)))
    end
    foreach(((_, f),) -> exchange!(m, f), read)
    read
end
_copy_state!(n, φ, ψ) = nothing # a constant keeps its own value
function _copy_state!(n, φ::Union{ScalarField,FaceScalarField,VectorField,FaceVectorField}, ψ)
    nameof(typeof(φ)) == nameof(typeof(ψ)) || throw(ArgumentError("FromSimulation: `$n` is a " *
        "$(nameof(typeof(φ))) here and a $(nameof(typeof(ψ))) in the source simulation"))
    length(φ) == length(ψ) || throw(ArgumentError("FromSimulation: `$n` has $(length(ψ)) values in the source " *
        "simulation and $(length(φ)) here; the two cases need the same mesh"))
    copyto!(φ, ψ)
end
_initial_value!(n, v, region) = Preprocess.initial_value!(Simulate.region_mesh(region), region.fields[n], v)
_initial_value!(n, ::PotentialFlow, region) = nothing

function _potential_flow!(n, v, region)
    n === :U || throw(ArgumentError("PotentialFlow() is an initial velocity: give it as `initial = (U = PotentialFlow(),)`"))
    Solvers.potential_flow!(region.models, region.numerics; v.ncorrectors, v.from_rest)
    nothing
end

"""
    initialise!(sim::Simulation, name, value)

Sets field `name` of a bound simulation, before `run!`: a number, a vector, a function of the cell centre
`x -> ...` (`x::SVector{3}`), `Box(...)`, `Sphere(...)` or, for `U`, `PotentialFlow()`.
"""
Fields.initialise!(sim::Simulation, name::Symbol, value) = (_initial!(sim.region, NamedTuple{(name,)}((value,))); sim)

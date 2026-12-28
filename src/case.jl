using XCALibre.ModelFramework: UNIT_BIND, UnitBind, units, warn_mixed_temperatures
using ScopedValues: with
using XCALibre.Mesh: PatchPair
using XCALibre.Driver: default_algorithm, Output, accepts, supports, pseudo_time, built_on, writes, restart_flux
using XCALibre.TimeIntegration: AbstractRunTime, first_step, marching
using XCALibre.Simulate: output!, field_units, Region, Settings, case_name
using XCALibre.ModelFramework: Declared, fields, params
using XCALibre.ModelPhysics: declare

# NEW SECTION: bind checks of the parts of Physics (section 12.1), each error listing the valid choices

const _GIVES_T = "SensibleEnthalpy() or InternalEnergy() (TotalEnergy() with Godunov())"

"""
    check_physics(physics, time)

Checks the parts of `physics` against each other and the `time` of the run: a missing or mismatched part is an `ArgumentError` that
lists the valid choices.
"""
function check_physics(m::Physics, time)
    flow, mat, e = params(m.flow), params(m.material), _solved_energy(params(m.energy))
    ModelPhysics.check_time_model(time, params(m.turbulence))
    m.turbulence === nothing || params(m.turbulence) isa Laminar || flow !== nothing && !(flow isa PrescribedMotion) ||
        _refuse("a turbulence model needs a solved flow: give `flow = Incompressible()` or another flow")
    flow !== nothing && mat === nothing &&
        _refuse("$(nameof(typeof(flow))) reads the properties of a material: give `material = $(_material_hint(flow))`")
    flow isa AbstractCompressible && !(mat isa IdealGas) &&
        _refuse("a $(nameof(typeof(flow)))() flow needs a material with an equation of state: give `material = IdealGas(...)`")
    flow isa AbstractMultiphase && !(mat isa TwoPhaseMixture) &&
        _refuse("a $(nameof(typeof(flow))) flow needs two phases: give `material = TwoPhaseMixture(...)`")
    flow isa DriftFlux && !iszero(mat.sigma) &&
        _refuse("a DriftFlux flow holds no surface for the surface tension: give `TwoPhaseMixture(...; sigma=0.0)`, or `flow = VOF(...)`")
    ModelPhysics.compressible(flow) && !(e isa Union{SensibleEnthalpy,InternalEnergy,TotalEnergy}) &&
        _refuse("a $(nameof(typeof(flow)))() flow needs an energy model that gives T: $_GIVES_T")
    flow isa EFM && !(e isa Union{Nothing,FilmEnergy}) &&
        _refuse("a film flow (EFM) takes `energy = FilmEnergy(...)`, not $(nameof(typeof(e)))()")
    e isa FilmEnergy && !(flow isa EFM && mat.cp isa Real && mat.kappa isa Real) &&
        _refuse("FilmEnergy() is that of a film: give `flow = EFM(...)` and `material = Newtonian(...; cp, kappa)`")
    (flow isa EFM) == (params(m.turbulence) isa AbstractFilmClosure) || params(m.turbulence) isa Union{Nothing,Laminar} ||
        _refuse("the turbulence of a film (EFM) is `FilmTurbulence()` or another AbstractFilmClosure, which is that of a film only")
    flow isa AbstractMultiphase && _check_mixture_energy(e, flow, mat)
    flow isa Incompressible && _check_heat(e, flow, mat)
    e isa Conduction && !(mat isa ConductingSolid) &&
        _refuse("Conduction() needs rho, cp and kappa from a material: give `material = ConductingSolid(...)`")
    mat !== nothing && :T ∈ values(map(ModelFramework.registry_name, ModelFramework.reads(mat))) && e === nothing &&
        _refuse("a law of the material reads T: give an energy model, $_GIVES_T")
    nothing
end

_solved_energy(e) = e
_solved_energy(::Isothermal) = nothing # as declared

function _check_heat(::Nothing, flow, mat)
    flow.gravity === nothing || _refuse("the pressure of an Incompressible() flow is less its hydrostatic part, so `gravity` acts on " *
        "differences of temperature only: give `energy = SensibleEnthalpy(Tref=...)`")
end
_check_heat(e, flow, mat) = _refuse("an Incompressible() flow takes `energy = SensibleEnthalpy(Tref=...)`, not $(nameof(typeof(e)))()")
function _check_heat(e::Union{SensibleEnthalpy,ModelPhysics.ConvectedHeat}, flow, mat)
    mat.cp isa Real && mat.kappa isa Real || _refuse("the energy equation of an Incompressible() flow needs constant cp and kappa: give " *
        "`material = Newtonian(...; cp, kappa)`")
    flow.gravity === nothing || mat.beta isa Real || _refuse("the buoyancy of an Incompressible() flow needs the thermal expansion " *
        "coefficient: give `material = Newtonian(...; beta)`")
end

_check_mixture_energy(::Nothing, flow, mat) = nothing
_check_mixture_energy(e, flow, mat) = _refuse("a $(nameof(typeof(flow))) flow takes `energy = SensibleEnthalpy(Tref=...)`, not $(nameof(typeof(e)))()")
function _check_mixture_energy(e::Union{SensibleEnthalpy,ModelPhysics.MixtureEnthalpy}, flow, mat)
    for (name, p) ∈ pairs(mat.phases)
        p.cp === nothing || p.kappa === nothing || continue
        _refuse("the energy equation needs cp and kappa of each phase: give `$name = Newtonian(...; cp, kappa)`")
    end
    flow isa DriftFlux && any(p -> p.mu isa AbstractLaw, values(mat.phases)) &&
        _refuse("the drag of a DriftFlux flow takes a constant viscosity of each phase")
end

"""
    check_algorithm(physics, algorithm, time)

Checks that `algorithm` solves the part of `physics` it is built on, takes its energy model and advances as `time` asks.
"""
function check_algorithm(m::Physics, algorithm, time)
    A = typeof(algorithm)
    scheme, mode = marching(time, pseudo_time(algorithm))
    part = _algorithm_part(m, Val(built_on(A)))
    e, total = params(m.energy), :rhoE ∈ writes(A)
    e isa TotalEnergy && !total && _refuse("TotalEnergy() is advanced by an algorithm that writes rhoE: use " *
        join(("$(nameof(B))()" for B ∈ components().algorithms if :rhoE ∈ writes(B)), " or ") *
        "; $(nameof(A)) takes SensibleEnthalpy() or InternalEnergy()")
    total && !(e isa TotalEnergy) && _refuse("$(nameof(A)) advances the total energy: give `energy = TotalEnergy()`")
    # an algorithm that marches in pseudo-time takes any integration there: it needs no order in time
    accepts(A, part) && (mode isa LocalTimeStepping || supports(A, scheme)) && return nothing
    valid = ["$(nameof(B))()" for B ∈ components().algorithms if built_on(B) === built_on(A) && accepts(B, part) && supports(B, scheme)]
    _refuse((accepts(A, part) ? "$(nameof(A)) solves no $(_how(time, scheme)) case: " :
        "$(nameof(A)) does not solve the $(nameof(typeof(part))) $(built_on(A)) part: ") *
        (isempty(valid) ? "no algorithm on the driver does" : "use " * join(valid, " or ")))
end
_how(::Steady, scheme) = "steady"
_how(::Transient, scheme) = "transient $(nameof(typeof(scheme)))()"
_refuse(msg) = throw(ArgumentError(msg))
_algorithm_part(m, ::Val{part}) where part = part ∈ (:flow, :energy) ? params(getfield(m, part)) : nothing
_material_hint(::AbstractCompressible) = "IdealGas(...)"
_material_hint(::AbstractMultiphase) = "TwoPhaseMixture(...)"
_material_hint(::PrescribedMotion) = "ConductingSolid(...)"
_material_hint(flow) = "Newtonian(...)"

# NEW SECTION: the Simulation of a Physics

"""
    Simulation(model::Physics, config::Configuration; time, output=Output(), monitors=(), checkpoint=nothing, restart=nothing,
        stop_at=nothing, report=Iterations(10), directory=pwd(), backend=nothing, workgroup=nothing, progress=false, overwrite=false,
        petsc_options="", strict_units=false, value_type=nothing, name=:main)
    Simulation(; regions=(name = (model, config), ...), interfaces=(name = Interface(...), ...),
        components=(name = component, ...), coupling=Monolithic(), time, settings...)

Binds the case: creates the fields of every part of `model` on its mesh, applies `config.initial`, binds the
boundary conditions and sets up the algorithm (`config.algorithm`, or `default_algorithm(model, time)`); `run!(sim)`
runs it, `sim[:U]` reads a field.

`time` is how the case advances and ends: [`Steady`](@ref)`(iterations=3000)` or [`Transient`](@ref)`(BDF2(); dt=1e-3, end_time=2.0)`. `output` is an
`Output` or `nothing`; `monitors` a collection of monitors; `checkpoint` a `Checkpoint`; `restart` `LatestCheckpoint()` or a
checkpoint directory; `stop_at` a `WallTime` before which a job ends; `report` the schedule of the lines of the log.
The backend is the mesh's: `backend=CPU(static=true)` and `workgroup` override it. Inputs given as
quantities (`using Unitful`) are converted to SI here, boundary and initial values in the dimension of their field;
`strict_units=true` makes a bare number for an input with a dimension an error (zero allowed, but for an absolute
temperature). `value_type` is the number type of the fields, the coefficients and the boundary values, by default the float
type of the mesh: `value_type=typeof(D)` with a parameter `D` that is a dual number of ForwardDiff.jl carries the
derivatives with respect to it through the run.

`regions` gives several cases that run together, each a `(model, config)` with its own mesh, fields, numerics and
algorithm, solved in the order given with one `time`, the smallest time step they allow. `interfaces` couple their patches
([`Interface`](@ref)) and `coupling` sets how a step solves them: [`Monolithic`](@ref), implicit across the interfaces, or
[`Partitioned`](@ref). `components` are models without a mesh ([`AbstractComponent`](@ref)) whose ports the interfaces
join to patches, `Interface(:fluid => :outlet, :core => :inlet; law, map=Averaged())`; they are updated at the start of each
coupling pass. A field or patch that several regions have is named with its region, `sim[:solid => :T]`,
`Forces(:fluid => :wall)`; each region writes to a folder of its name; `petsc_options` may give the options of each
region under its name.
"""
Driver.Simulation(model::Physics, numerics::Configuration; name::Symbol=:main, settings...) =
    Simulation(; regions=NamedTuple{(name,)}(((model, numerics),)), settings...)
function Driver.Simulation(; regions::NamedTuple, interfaces::NamedTuple=(;), components::NamedTuple=(;), coupling=Monolithic(), time=nothing, output=Output(), monitors=(), checkpoint=nothing,
        restart=nothing, stop_at=nothing, report=Iterations(10), directory=pwd(), backend=nothing, workgroup=nothing, progress=false, overwrite=false,
        petsc_options="", strict_units=false, value_type=nothing, runtime=nothing)
    runtime === nothing || throw(Removed08("Simulation(model, config; runtime=Runtime(...))", _TIME_08))
    time isa AbstractRunTime || _refuse("give how the case advances, `Simulation(model, config; time=Steady(iterations=n))` or " *
        "`time=Transient(scheme; dt, end_time)`" * (isnothing(time) ? "" : "; got $time"))
    _check_regions(regions)
    isnothing(value_type) || (regions = map(((m, c),) -> (_on_domain(m, with_value_type(m.domain, value_type)), c), regions))
    any(r -> carries_derivatives(first(r).domain), regions) && !(isnothing(output) && isnothing(checkpoint) && isnothing(restart) &&
        monitors ∈ (nothing, (), (;)) && isempty(interfaces) && isempty(components)) && _refuse("a run whose values carry derivatives writes and reads no " *
        "files and couples no regions: give `output=nothing` and no `checkpoint`, `restart`, `monitors`, `interfaces` or `components`")
    _check_components(components, regions)
    _check_interfaces(interfaces, regions, components)
    with(UNIT_BIND => UnitBind(strict_units)) do
        time, output, checkpoint, report = map(to_si, (time, output, checkpoint, report), (nothing, nothing, nothing, nothing),
            ("`time`", "`output`", "`checkpoint`", "`report`"))
        interfaces = NamedTuple{keys(interfaces)}(map(i -> to_si(i, nothing, "the interfaces"), values(interfaces)))
        components = NamedTuple{keys(components)}(map(c -> to_si(c, nothing, "the components"), values(components)))
        model = first(first(regions))
        TF = float_type(model.domain)
        clock = Clock(TF; dt=first_step(time))
        dims = Dict(name => UnitBind(UNIT_BIND[]) for name ∈ keys(regions))
        launch = map(((m, _),) -> launch_settings(something(backend, Mesh._get_backend(m.domain)), something(workgroup, AutoTune())), regions)
        in_region(f, name) = with(() -> Driver._launched(f, launch[name]), UNIT_BIND => dims[name])
        # every region's fields are made before the conditions that read those of another
        models = NamedTuple{keys(regions)}(map(name -> in_region(() -> declare_region(first(regions[name]), last(regions[name]).boundaries), name), keys(regions)))
        joined = [name => _sides(name, i, models) for (name, i) ∈ pairs(interfaces)]
        foreach(((name, sides),) -> _check_coupled(name, sides), joined)
        faced = map(c -> [Simulate.FacedPatch(region, patch, models[region].domain, ModelPhysics.physics_fields(models[region]))
            for (region, patch) ∈ Driver.faced_patches(c)], components)
        on_patch(spec, region) = in_region(() -> ModelFramework.allocate(spec, models[region].domain), region)
        foreach((c, ps) -> Driver.patch_fields!(c, ps, on_patch), components, faced)
        patches = Iterators.flatten((Iterators.flatten(ss for (_, ss) ∈ joined), faced...))
        runs = Driver.RegionRun[in_region(name) do
            bind_region(name, models[name], last(regions[name]), clock, [s for s ∈ patches if s isa Simulate.RegionPatch && s.region === name];
                time, output, options=(; petsc_options=_petsc_options(petsc_options, name, regions)), launch=launch[name])
        end for name ∈ keys(regions)]
        interfaces = [in_region(() -> Driver.BoundInterface(name, sides, interfaces[name]), Simulate.patch_side(sides).region) for (name, sides) ∈ joined]
        components = [Driver.ComponentRun(name, c, Simulate.Port[p for (_, ss) ∈ joined for p ∈ ss if p isa Simulate.Port && p.component === name],
            faced[name], first(models).domain, clock) for (name, c) ∈ pairs(components)]
        sim = Simulation(runs; time, interfaces, components, coupling, output,
            monitors=_monitors_in_si(monitors, dims), stop_at, report, progress, directory, checkpoint, restart, overwrite)
        output === nothing || foreach(_attach_state!, runs)
        warn_mixed_temperatures()
        sim
    end
end

function _check_regions(regions)
    isempty(regions) && _refuse("`regions` is empty: give `regions = (name = (model, config), ...)`")
    all(r -> r isa Tuple{Physics,Configuration}, regions) || _refuse("each region is `name = (model, config)`, a Physics and a Configuration")
    foreach(_check_name, keys(regions))
    models = map(first, values(regions))
    allequal(map(m -> (value_type(m.domain), float_type(m.domain)), models)) || _refuse("the meshes of the regions have one float type; given " *
        join(map(m -> value_type(m.domain), models), ", "))
    allequal(map(m -> Driver.n_ranks(m.domain), models)) || _refuse("the meshes of the regions are on the same ranks: distribute each one")
end
# a name is that of a folder too
_check_name(n::Symbol) = occursin(r"^[\p{L}_][\p{L}\p{N}_-]*$", String(n)) ||
    _refuse("$(repr(n)) cannot name a region: use letters, digits, `_` and `-`")

# the options of each region under its name, or one set for all
_petsc_options(o, name, regions) = o
_petsc_options(o::NamedTuple, name, regions) = length(regions) > 1 && all(∈(keys(regions)), keys(o)) ? get(o, name, "") : o

# a monitor in the dimensions of the fields of its region; one that names none, in those that every region agrees on
_monitors_in_si(m::Union{Nothing,AbstractMonitor,Pair}, dims) = _monitors_in_si(isnothing(m) ? () : (m,), dims)
_monitors_in_si(ms, dims) = map(m -> _monitor_in_si(m, dims), Tuple(ms))
_monitor_in_si((name, m)::Pair, dims) = name => (haskey(dims, name) ? with(() -> to_si(m, nothing, "the monitors"), UNIT_BIND => dims[name]) : m)
function _monitor_in_si(m, dims)
    all = UnitBind(UNIT_BIND[])
    mergewith!((a, b) -> a == b ? a : nothing, all.fields, (d.fields for d ∈ values(dims))...)
    with(() -> to_si(m, nothing, "the monitors"), UNIT_BIND => all)
end

# the parts of a region with their fields
function declare_region(model, boundaries)
    model = declare(_connected(model, boundaries))
    merge!(UNIT_BIND[].fields, _field_units(model))
    model
end

# a region of a case for the driver: its inputs in SI, its conditions bound, those of the interfaces on its `sides` among
# them, its initial values applied, its algorithm set up
function bind_region(name, model, given::Configuration, clock, sides; time, output, options, launch)
    in_si(a) = to_si(a, nothing, "the algorithm")
    algorithm = in_si(given.algorithm)
    check_physics(model, time)
    algorithm = something(algorithm, in_si(default_algorithm(model, time)), Some(nothing))
    algorithm === nothing && throw(ArgumentError("no algorithm solves a $(nameof(typeof(params(model.flow)))) " *
        "$(lowercase(string(nameof(typeof(time))))) case: give `Configuration(algorithm=...)`"))
    check_algorithm(model, algorithm, time)
    # the initial values (user functions) stay out of the region's type: each would compile the run again
    boundaries = _bind_boundaries(_with_interfaces(_energy_conditions(given.boundaries, model), model, sides), model)
    settings(what) = Settings(what, getproperty(given, what); alias=_solved_names(model))
    numerics = Configuration(; algorithm, schemes=settings(:schemes), solvers=settings(:solvers), boundaries)
    region = Region(name, model.domain, clock, ModelPhysics.physics_fields(model), numerics, model;
        scheme=first(marching(time, pseudo_time(algorithm))), sides, values=ModelPhysics.physics_values(model))
    foreach(s -> s.bound = region, sides)
    flow = params(model.flow)
    flow === nothing || ModelPhysics.prescribed(flow) || for (n, spec) ∈ pairs(ModelFramework.fields(flow)) # a solved flow is no region model yet
        region.register.declared[n] = spec
    end
    foreach(n -> region.register.declared[n] = ModelPhysics.flux_field(n), keys(ModelPhysics.face_fluxes(model.flow, model.material)))
    _initial!(region, given.initial)
    output === nothing || foreach(((n, f),) -> output!(region, n, f), _written(model))
    Driver.RegionRun(region, algorithm; time, options, launch)
end

# NEW SECTION: interfaces

function _check_interfaces(interfaces, regions, components)
    isempty(interfaces) || length(regions) + length(components) > 1 || _refuse("an interface joins two regions: give `regions` with both")
    foreach(_check_name, keys(interfaces))
    shared = intersect(keys(interfaces), (keys(regions)..., keys(components)...))
    isempty(shared) || _refuse("$(first(shared)) names an interface and a region or component: they share one set of names")
    for (name, i) ∈ pairs(interfaces)
        i isa Interface || _refuse("the interface $name is an `Interface(:region => :patch, :region => :patch; law)`, got $(typeof(i))")
        for (part, place) ∈ i.sides
            haskey(regions, part) && continue
            haskey(components, part) || _refuse("the interface $name joins the region $part, which the case does not have: it has " *
                join((keys(regions)..., keys(components)...), ", "))
            place ∈ Driver.port_names(components[part]) || _refuse("the interface $name joins the port $place of $part, whose ports are " *
                join(Driver.port_names(components[part]), ", "))
        end
        at_ports = count(((part, _),) -> haskey(components, part), i.sides)
        at_ports == 2 && _refuse("the interface $name joins two ports: give the two components as one")
        at_ports == 1 && !(i.map isa Averaged) && _refuse("the interface $name joins a patch to a port: give `map=Averaged()`")
        at_ports == 1 && isnothing(i.law) && _refuse("the interface $name joins a patch to a port, which takes a law")
        at_ports == 0 && i.map isa Averaged && _refuse("the interface $name joins two patches, which Averaged() does not do yet: match " *
            "their faces with `map=Conformal()`, or put a component between them")
        isnothing(i.law) || any(M -> i.map isa M, Simulate.maps(i.law)) || _refuse("the interface $name: $(nameof(typeof(i.law))) does not work " *
            "with $(nameof(typeof(i.map)))(), only with $(join(("$(nameof(M))()" for M ∈ Simulate.maps(i.law)), ", ")), at the port of a component")
        allunique(first.(i.sides)) || _refuse("the interface $name joins two patches of the region $(first(first(i.sides))): connect them, " *
            "`Periodic(a, b)`, or give two regions")
    end
    joined = [side for i ∈ values(interfaces) for side ∈ i.sides]
    for (name, c) ∈ pairs(components), port ∈ Driver.port_names(c)
        n = count(==(name => port), joined)
        n == 1 || _refuse((n == 0 ? "no interface joins" : "$n interfaces join") * " the port $port of the component $name: give one " *
            "`Interface(:region => :patch, :$name => :$port; law, map=Averaged())`")
    end
end

function _check_components(components, regions)
    foreach(_check_name, keys(components))
    shared = intersect(keys(components), keys(regions))
    isempty(shared) || _refuse("$(first(shared)) names a region and a component: they share one set of names")
    for (name, c) ∈ pairs(components)
        c isa AbstractComponent || _refuse("the component $name is an AbstractComponent, got $(typeof(c))")
        for (region, patch) ∈ Driver.faced_patches(c)
            haskey(regions, region) || _refuse("the component $name faces $(repr(region => patch)), of no region of the case: it has " *
                join(keys(regions), ", "))
            b = [b.name for b ∈ Driver._boundaries(first(regions[region]).domain)]
            patch ∈ b || _refuse("the component $name faces $(repr(region => patch)); the patches there are $(join(b, ", "))")
        end
    end
end

# the two sides of an interface, their conditions still to bind
_sides(name, i::Interface, models) = Simulate.join_sides!(map((1, 2), i.sides) do k, (part, place)
    haskey(models, part) || return Simulate.Port(name, k, part, place, i.law, i.map)
    m = models[part]
    names = isnothing(i.law) ? () : Tuple(first(Simulate.face_source(m, f)) for f ∈ Simulate.coupled_fields(i.law, m))
    Simulate.InterfaceSide(name, k, part, place, i.law, i.relax, m.domain, ModelPhysics.physics_fields(m), names)
end...)
function _check_coupled(name, (a, b))
    film = count(Simulate.on_film, (a, b))
    a.law isa FilmSurface && film != 1 && _refuse("the interface $name: FilmSurface() joins the surface of a film to a gas, " *
        "`Interface(:gas => :floor, :film; law=FilmSurface())`")
    film > 0 && any(s -> Simulate.on_film(s) && s.patch !== (a.law isa FilmSurface ? :surface : :underside), (a, b)) && a.law isa Union{FilmSurface,ConjugateHeat} &&
        _refuse("the interface $name: FilmSurface() joins the `:surface` of a film, ConjugateHeat() its `:underside`")
    a isa Simulate.InterfaceSide && b isa Simulate.InterfaceSide && length(a.names) != length(b.names) && _refuse("the interface $name couples " *
        "$(join(a.names, ", ")) of $(a.region) and $(join(b.names, ", ")) of $(b.region): give both regions an energy model or neither")
end

# the conditions of a region with those of the interfaces on it, for the variables that solve the coupled fields
function _with_interfaces(boundaries, model, sides)
    given = boundaries
    for s ∈ sides, (k, name) ∈ (s isa Simulate.InterfaceSide ? pairs(s.names) : ())
        side = Simulate.side_type(s, k)
        law = Driver._on_ranks(() -> Simulate.bind_side(s.law, side, model, Discretise.PatchView(s.geometry, s.faces)), model.domain, "the interface $(s.interface)")
        Simulate.on_film(s) && (push!(s.conditions, Simulate.film_condition(s, k, law)); continue)
        bcs = get(given, name, AbstractBoundary[])
        any(bc -> hasproperty(bc, :patch) && bc.patch === s.patch, bcs) && _refuse("the interface $(s.interface) gives `$name` on " *
            "the patch $(s.patch) of the region $(s.region): remove the condition the case has there")
        given = merge(given, NamedTuple{(name,)}(([bcs...; Simulate.InterfaceCondition(s.patch, law, side, Val(Simulate.sends(law, Simulate.side_type(s.other, k))))],)))
    end
    given
end

# what the output holds beside the fields, so that it is a restart source
function _attach_state!(run)
    flux = restart_flux(run.algorithm)
    flux === missing || attach_state!(run.output.writer, flux, run.region.clock; units=isnothing(flux) ? nothing : field_units(run.region, flux))
end

# the fields each part marks for output
_written(m::Physics) = Iterators.flatten(map(_declared_output, (m.flow, m.material, m.turbulence, m.energy, m.models...)))
_declared_output(::Nothing) = ()
_declared_output(d::Declared) =
    (n => getproperty(d, n) for (n, s) ∈ pairs(ModelFramework.fields(d.params)) if s isa FieldSpec && s.output)
_declared_output(m) = ()

# NEW SECTION: numerics bound to the mesh

# the model on its domain with the periodic pairs of `boundaries` connected (a domain that connects them so already is kept)
function _connected(m::Physics, boundaries)
    given = [p for bcs ∈ values(boundaries) if bcs isa AbstractVector for p ∈ bcs if p isa PatchPair]
    pairs = unique(p -> minmax(p.patch1, p.patch2), given)
    isempty(pairs) && return m
    for p ∈ pairs, q ∈ given
        minmax(q.patch1, q.patch2) != minmax(p.patch1, p.patch2) || (q.axis, q.origin) == (p.axis, p.origin) || _refuse("the fields give " *
            "Periodic($(repr(p.patch1)), $(repr(p.patch2))) with different axes: write the pair once and give it to every field")
    end
    domain = connect(m.domain, pairs)
    domain.connections == m.domain.connections ? m : _on_domain(m, domain)
end
_on_domain(m::Physics, domain) = Physics(m.flow, m.material, m.turbulence, m.energy, m.sources, m.models, domain)

# what the case names `T` by the variable its energy model solves
_solved_names(m::Physics) = (v = ModelPhysics.energy_variable(params(m.energy)); v === :T ? (;) : NamedTuple{(v,)}((:T,)))
function _energy_conditions(boundaries, m)
    solved = _solved_names(m)
    for n ∈ keys(solved)
        haskey(boundaries, n) && _refuse("give the conditions of the temperature, `boundaries = (T = [Dirichlet(:inlet, 300.0), ...],)`: " *
            "the energy model makes those of `$n` from them")
    end
    isempty(solved) ? boundaries : NamedTuple(k === :T ? only(keys(solved)) => v : k => v for (k, v) ∈ pairs(boundaries))
end

# the conditions of each field on the patches of the mesh, each bound to the parts it reads
function _bind_boundaries(boundaries, m::Physics)
    dims, solved = UNIT_BIND[].fields, _solved_names(m)
    in_si(n, bcs::AbstractVector) = [to_si(bc, get(dims, get(solved, n, n), nothing), "the condition of `$(get(solved, n, n))`$(_on(bc))") for bc ∈ bcs]
    in_si(n, bcs::Tuple) = bcs
    bcs = Discretise.bind_patches(NamedTuple{keys(boundaries)}(map(in_si, keys(boundaries), values(boundaries))), m.domain)
    NamedTuple{keys(bcs)}(map(n -> map(bc -> bind_parts(bc, n, m, bcs), bcs[n]), keys(bcs)))
end
bind_parts(bc, name, m, bcs) = haskey(_solved_names(m), name) ?
    ModelPhysics.energy_condition(bc, ModelPhysics.EnergyOf(params(m.energy), params(m.material))) : bc
function bind_parts(bc::ModelPhysics.ExternalWall, name, m, bcs)
    solved = first(Simulate.face_source(m, :T))
    name === solved || _refuse("ExternalWall$(_on(bc, m)) is a condition of `T`, not of `$name`")
    at = Discretise.PatchView(m.domain, bc)
    own = Driver._on_ranks(() -> ModelPhysics.conducting_side(params(m.energy), m, at), m.domain, "ExternalWall$(_on(bc, m))")
    ModelPhysics.ExternalWall(bc.patch, bc.value, bc.extra_flux, own)
end
function bind_parts(bc::FixedHeatFlux, name, m, bcs)
    params(m.energy) isa FilmEnergy && _refuse("FixedHeatFlux$(_on(bc, m)): no heat enters through the edge of a film; its wall gives it `FilmEnergy(q_wall=...)`")
    ModelPhysics.conducts(params(m.energy)) && name === first(Simulate.face_source(m, :T)) || return bc
    FixedHeatFlux(bc.patch, bc.value, ModelPhysics.conducting_side(params(m.energy), m, nothing))
end
# the conditions of an inlet with the gas of the region and the area of the patch
function bind_parts(bc::TotalTemperature, name, m, bcs)
    name === first(Simulate.face_source(m, :T)) && m.material !== nothing && params(m.material) isa IdealGas ||
        _refuse("TotalTemperature$(_on(bc, m)) is a condition of the temperature of a gas: give Dirichlet")
    TotalTemperature(bc.patch, bc.value, ModelPhysics.EnergyOf(params(m.energy), params(m.material)))
end
function bind_parts(bc::TotalPressure, name, m, bcs)
    name === :p || _refuse("TotalPressure$(_on(bc, m)) is a condition of `p`, not of `$name`")
    params(m.flow) isa Incompressible && return bc
    params(m.material) isa IdealGas || _refuse("TotalPressure$(_on(bc, m)) takes an Incompressible() flow or a gas")
    T = only(T for T ∈ bcs[first(Simulate.face_source(m, :T))] if patch_index(T) == patch_index(bc))
    T isa Union{TotalTemperature,Dirichlet,DirichletFunction} || _refuse("TotalPressure$(_on(bc, m)) needs the temperature of the gas that " *
        "enters: give TotalTemperature or Dirichlet for `T` there, not $(nameof(typeof(T)))")
    TotalPressure(bc.patch, bc.value, ModelPhysics.EnergyOf(params(m.energy), params(m.material)), T)
end
function bind_parts(bc::MassFlowInlet, name, m, bcs)
    name === :U || _refuse("MassFlowInlet$(_on(bc, m)) is a condition of `U`, not of `$name`")
    params(m.flow) isa EFM && _refuse("MassFlowInlet$(_on(bc, m)) is no condition of a film: give the velocity, Dirichlet")
    patch = Discretise.PatchView(m.domain, bc)
    bc.direction isa Discretise.VectorValue && (_inwards(bc.direction, patch) || _refuse("MassFlowInlet$(_on(bc, m)): its `direction` does not point into the region"))
    MassFlowInlet(bc.patch, bc.mdot, bc.direction, ModelPhysics.patch_area(patch))
end
function bind_parts(bc::FlowDirection, name, m, bcs)
    name === :U || _refuse("FlowDirection$(_on(bc, m)) is a condition of `U`, not of `$name`")
    bc.value isa Discretise.VectorValue && (_inwards(bc.value, Discretise.PatchView(m.domain, bc)) || _refuse("FlowDirection$(_on(bc, m)): the direction does not point into the region"))
    bc
end
_inwards(d, patch) = !global_any(any(>=(0), Array(patch.normals .⋅ Ref(SVector{3}(d)))), getfield(patch, :mesh))
_on(bc) = hasproperty(bc, :patch) ? " on $(repr(bc.patch))" : ""
_on(bc, m) = " on $(repr(Discretise._patch_name(bc.patch, get_boundaries(m.domain.boundaries))))"

# the dimension of each field the parts of a declared model own, by name
_field_units(m::Physics) = Dict(n => s.units for part ∈ (m.flow, m.material, m.turbulence, m.energy, m.models...)
    if part isa Declared for (n, s) ∈ pairs(ModelFramework.fields(part.params)) if s isa FieldSpec && s.units isa SI.Dimension)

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
    union!(region.register.given, keys(initial))
    foreach(((n, v),) -> _initial_value!(n, v, region), pairs(initial)) # potential flow reads the others: they come first
    foreach(((n, v),) -> v isa PotentialFlow && _potential_flow!(n, v, region), pairs(initial))
end
# the region of the same name, or that of a one-region run
_region_of(sim, name) = (r = sim.regions; length(r) == 1 ? only(r) : Driver.find_run(sim, name).region)
function _initial!(region, from::FromSimulation)
    source = _region_of(from.sim, region.name).fields
    foreach(n -> haskey(source, n) && (push!(region.register.given, n); _copy_state!(n, region.fields[n], source[n])), keys(region.fields))
end
function _initial!(region, from::FromFile)
    read = _read_initial!(region, from, collect(pairs(region.fields)))
    isempty(read) && throw(ArgumentError("FromFile: $(from.dir) holds none of the fields " * join(keys(region.fields), ", ")))
    union!(region.register.given, first.(read))
end
_initial_value!(n, v::FromFile, region) =
    isempty(_read_initial!(region, v, [n => region.fields[n]])) && throw(ArgumentError("FromFile: $(v.dir) has no file `$n`"))

# the cell fields of `fields` the time directory holds
function _read_initial!(region, from, fields)
    m = Simulate.region_mesh(region)
    try
        dir = Driver.rank_part(m, from.dir)
        Driver.read_fields!(m, dir, fields; cell=true, region=Driver.region_folder(dir, region.name))
    catch e
        throw(ArgumentError("FromFile: " * sprint(showerror, e)))
    end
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

Sets field `name` (`:fluid => :T` with several regions) of a bound simulation, before `run!`: a number, a vector, a function of the cell centre
`x -> ...` (`x::SVector{3}`), `Box(...)`, `Sphere(...)` or, for `U`, `PotentialFlow()`.
"""
function Fields.initialise!(sim::Simulation, name::Union{Symbol,Pair{Symbol,Symbol}}, value)
    region, n = Driver.of_region(Driver.has_field, sim, name)
    Driver._launched(() -> _initial!(region, NamedTuple{(n,)}((value,))), Driver.find_run(sim, region.name))
    sim
end

# NEW SECTION. Components, as the driver keeps them

# a component of the simulation: its model bound on a region without cells, the ports and patches its `ports` names
struct ComponentRun
    name::Symbol
    model::Bound
    ports::Vector{Port}
    patches::Vector{FacedPatch}
    log::RunLog
end
Base.show(io::IO, c::ComponentRun) = print(io, "ComponentRun(:", c.name, ", ", nameof(typeof(c.model.params)), ")")
Base.getproperty(c::ComponentRun, s::Symbol) = s === :region ? getfield(c, :model).region : getfield(c, s)

_ports(component) = (p = ports(component); p isa Union{Symbol,Pair} ? (p,) : Tuple(p))
port_names(component) = Tuple(p for p ∈ _ports(component) if p isa Symbol)
faced_patches(component) = Tuple(p for p ∈ _ports(component) if p isa Pair)

# what a component reads beside its own values: its ports by name, and the patches it faces
reads(c::AbstractComponent) = merge(NamedTuple(n => n for n ∈ port_names(c)), isempty(faced_patches(c)) ? (;) : (; patches=:patches),
    _pairs(dependencies(c)))

# the face data the component owns (`PatchFieldSpec`), made on the patches it faces before the regions bind the conditions
# that read them; `make(spec, region)` allocates it
function patch_fields!(component, patches, make)
    for (n, spec) ∈ pairs(fields(component)), at ∈ (spec isa PatchFieldSpec ? _places(spec.patch) : ())
        i = findfirst(p -> place(p) == at, patches)
        isnothing(i) && throw(ArgumentError("$(model_name(component)) declares `$n` on $(repr(at)), which is not among its ports, " *
            join(repr.(_ports(component)), ", ")))
        patches[i].data[n] = make(_on_patch(spec, last(at)), first(at))
    end
end
_places(p::Pair) = (p,)
_places(ps) = Tuple(ps)
_on_patch(::PatchFieldSpec{T}, patch) where T = PatchFieldSpec(patch, T)
_data_of(at::Pair, patches, n) = only(p.data[n] for p ∈ patches if place(p) == at)
_data_of(ats, patches, n) = map(at -> _data_of(at, patches, n), Tuple(ats))

# bound on the ranks of `mesh`, its regions and interfaces bound before it
function ComponentRun(name, component, ports, patches, mesh, clock)
    own = fields(component)
    for (n, s) ∈ pairs(own)
        s isa Union{ScalarSpec,PatchFieldSpec} || throw(ArgumentError("$(model_name(component)) has no mesh: its fields are " *
            "ScalarSpec or PatchFieldSpec, `$n` is a $(nameof(typeof(s)))"))
    end
    faced = NamedTuple(n => _data_of(s.patch, patches, n) for (n, s) ∈ pairs(own) if s isa PatchFieldSpec)
    region = Region(name, NoCells(mesh), clock, faced, (;))
    foreach(p -> share!(region, getfield(p, :name), p), ports)
    isempty(patches) || share!(region, :patches, Tuple(patches))
    ComponentRun(name, bind_model(component, region), ports, patches, RunLog{typeof(clock.time)}(name, ()))
end
_logged(sim, c::ComponentRun, n) = Symbol(c.name, '.', n)

# an algorithm that sets the time itself takes no limit from a component
function _check_step_limit(c::ComponentRun, runs)
    i = findfirst(r -> sets_time(r.algorithm), runs)
    isnothing(i) || isempty(step_limits(c.model)) || throw(ArgumentError("the component $(c.name) limits the time step (`max_dt`), which " *
        "$(nameof(typeof(runs[i].algorithm.params))) sets itself as it solves: give a time integration that takes the step of the run (`Implicit()`)"))
end

faces(c::ComponentRun, s) = any(p -> place(p) == place(s), c.patches)
find_component(sim, name) = (i = findfirst(c -> c.name === name, sim.components); isnothing(i) ? nothing : sim.components[i])

# in a pass before the regions, from what they last sent: the balance of its ports then compares what it used with what
# the patches have after it
function update!(c::ComponentRun, sim)
    _launched(first(sim.runs)) do
        update!(c.model)
        for p ∈ c.ports
            took!(p)
            _on_side(send!, sim, p)
        end
    end
    # the other side of an interface reads what this one absorbs
    isempty(c.patches) || send_all!(sim, (s for s ∈ _sides(sim) if faces(c, s)))
end

record!(c::ComponentRun, step) = _record_residuals!(c.log, c.model, step)
# whether its residuals, as they now stand, are within their tolerances
settled(c::ComponentRun) = all(((n, r),) -> r <= convergence(c.model, n), pairs(residuals(c.model)))

# NEW SECTION. State

_values(c::ComponentRun) = (own = fields(c.model.params); NamedTuple(n => getproperty(c.model, n) for (n, s) ∈ pairs(own) if s isa ScalarSpec))
_patch_arrays(c::ComponentRun) = [a for p ∈ c.patches for (_, a) ∈ sort!(collect(p.data); by=first)]
# the parts of its setup: its values are kept as such, its ports by their interfaces
checkpoint_state(m::Bound{<:AbstractComponent}) =
    parts_state(m, setdiff(keys(getfield(m, :parts)), keys(fields(m.params)), keys(reads(m.params))))

component_state(c::ComponentRun) = (; values=map(v -> v[], _values(c)), state=checkpoint_state(c.model),
    received=BinaryState(map(Array, _patch_arrays(c))))
function restore_values!(c::ComponentRun, (; values, state, received))
    foreach(set!, _values(c), values)
    isnothing(state) || restore_state!(c.model, state)
    foreach(copyto!, _patch_arrays(c), received[])
end
checkpoint_state(c::ComponentRun) = (; log=checkpoint_state(c.log), component_state(c)...)
restore_state!(c::ComponentRun, s::NamedTuple) = (restore_state!(c.log, s.log); restore_values!(c, s))

# NEW SECTION. Series of the values

# the values and residuals of a component, `postProcessing/<name>/values.csv`; on in a run that writes output
struct ComponentValues <: AbstractMonitor
    component::ComponentRun
end
has_values(c) = !isempty(_values(c)) || !isempty(residuals(c.model))
spans_regions(::ComponentValues) = true
monitor_name(m::ComponentValues) = String(m.component.name)
series_file(m::ComponentValues, folder="") = joinpath("postProcessing", monitor_name(m), "values.csv")
update!(::ComponentValues, sim) = nothing
_data(m::ComponentValues, d) = (type="ComponentValues", component=m.component.name)
row(m::ComponentValues, sim) = (; _numbers_of(_values(m.component))...,
    (Symbol(:residual_, n) => Float64(r) for (n, r) ∈ pairs(residuals(m.component.model)))...)
_numbers_of(vs) = (; (k => x for (n, v) ∈ pairs(vs) for (k, x) ∈ _entries(n, v[]))...)
_entries(n, x::Number) = (n => x,)
_entries(n, x) = (Symbol(n, :_, i) => x[i] for i ∈ eachindex(x))

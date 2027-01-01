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

# what a component has beside its own values: its ports by name, and the patches it faces
beside(c::AbstractComponent, region) = (; (n => lookup(region, n) for n ∈ (port_names(c)..., (isempty(faced_patches(c)) ? () : (:patches,))...))...)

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
    ComponentRun(name, define!(bind_component(component, region)), ports, patches, RunLog{typeof(clock.time)}(name, ()))
end
_logged(sim, c::ComponentRun, n) = Symbol(c.name, '.', n)

faces(c::ComponentRun, s) = any(p -> place(p) == place(s), c.patches)
find_component(sim, name) = (i = findfirst(c -> c.name === name, sim.components); isnothing(i) ? nothing : sim.components[i])

# in a pass before the regions, from what they last sent: the balance of its ports then compares what it used with what
# the patches have after it
function update!(c::ComponentRun, sim)
    _launched(first(sim.runs)) do
        before = map(v -> v[], _values(c))
        update!(c.model)
        c.model.cache[:change] = map((v, x) -> _change(v[], x), _values(c), before)
        for p ∈ c.ports
            took!(p)
            _on_side(send!, sim, p)
        end
    end
    # the other side of an interface reads what this one absorbs
    isempty(c.patches) || send_all!(sim, (s for s ∈ _sides(sim) if faces(c, s)))
end

# what the last pass changed of a value, relative to it
_change(x, before) = Float64(norm(x - before)/max(norm(x), floatmin(float(real(eltype(x))))))
residuals(m::Bound{<:AbstractComponent}) = _changes(m)
_changes(m) = get(() -> map(_ -> Inf, _named_values(m)), m.cache, :change)
function start_values!((; model)::ComponentRun)
    specs, m = fields(model.params), domain(model.region)
    foreach((n, v) -> (set!(v, allocate(specs[n], m)[]); keep_old!(v)), keys(_named_values(model)), values(_named_values(model)))
    delete!(model.cache, :change)
    start!(model)
end
begin_step!(c::ComponentRun) = (foreach(keep_old!, _values(c)); begin_step!(c.model))

record!(c::ComponentRun, step) = _record_residuals!(c.log, c.model, step)
# whether its residuals, as they now stand, are within their tolerances
settled(c::ComponentRun) = all(((n, r),) -> r <= tolerance(c.model, n), pairs(residuals(c.model)))

# NEW SECTION. State

_values(c::ComponentRun) = _named_values(c.model)
_named_values(m) = NamedTuple(n => getproperty(m, n) for (n, s) ∈ pairs(fields(m.params)) if s isa ScalarSpec)
_patch_arrays(c::ComponentRun) = [a for p ∈ c.patches for (_, a) ∈ sort!(collect(p.data); by=first)]
# its values are kept as such, its ports by their interfaces
checkpoint_state(m::Bound{<:AbstractComponent}) = (; change=_changes(m))
restore_state!(m::Bound{<:AbstractComponent}, s::NamedTuple) = (m.cache[:change] = s.change; nothing)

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
series_file(m::ComponentValues, ::Recorded, folder) = joinpath("postProcessing", monitor_name(m), "values.csv")
_data(m::ComponentValues, d) = (type="ComponentValues", component=m.component.name)
measure(m::Bound{ComponentValues}) = (c = m.params.component; (; _numbers_of(_values(c))...,
    (Symbol(:residual_, n) => Float64(r) for (n, r) ∈ pairs(residuals(c.model)))...))
_numbers_of(vs) = (; (k => x for (n, v) ∈ pairs(vs) for (k, x) ∈ _entries(n, v[]))...)
_entries(n, x::Number) = (n => x,)
_entries(n, x) = (Symbol(n, :_, i) => x[i] for i ∈ eachindex(x))

# NEW SECTION. Fields registered by name

# the fields registered in `role`, `name => field` in order, and that of `name`, or nothing
entries(r::Region, role::Symbol) = Pair{Symbol,Any}[e.name => e.field for e ∈ r.register.entries if e.role === role]
function entry(r::Region, role::Symbol, name::Symbol)
    i = findfirst(e -> e.role === role && e.name === name, r.register.entries)
    isnothing(i) ? nothing : r.register.entries[i].field
end
# what `new` does not hold yet, taken from `old`
function Base.union!(new::Register, old::Register)
    foreach(e -> any(x -> (x.role, x.name) === (e.role, e.name), new.entries) || push!(new.entries, e), old.entries)
    foreach(((n, spec),) -> get!(new.declared, n, spec), old.declared)
    union!(new.given, old.given)
    new
end

"""
    declare!(region, name, spec, owner)

Registers the declaration `spec` of the field `name` of `owner`, a model or monitor; refused when the region has one.
"""
function declare!(r::Region, name::Symbol, spec, owner)
    haskey(r.register.declared, name) && throw(ArgumentError("$(model_name(owner)) declares `$name`, which another part of the " *
        "region owns: give one of them another name, a model with Scoped(:name, model), a monitor with `name=`"))
    r.register.declared[name] = spec
end

"""
    output!(region, name, field)

Marks `field` for output: the writer writes it with the results under `name`, after the fields marked
before it. Until models declare their fields (stage 7a) the adapter marks what today's cases write;
an algorithm adds its work fields at write time (`output_fields`).
"""
output!(r::Region, name::Symbol, field) = (push!(r.register.entries, Entry(:output, name, field, false)); nothing)

"""
    restart_data!(region, name, field; oriented=false)

Marks `field` (or a tuple of arrays) as state `region` carries from one step to the next, under `name`:
`snapshot` copies it and `restore!` puts it back. The cell and face fields of the region are restart
data already; a component marks what else it cannot rebuild (a face flux, the running mean of a monitor).
`oriented=true` for a face flux: its sign follows the face, so a file that reverses the face negates it.
Until models declare their fields (stage 7a) the algorithm that allocates such a field marks it.
"""
function restart_data!(r::Region, name::Symbol, field; oriented=false)
    known = restart_field(r, name)
    taken = !isnothing(known) && known !== field || haskey(r.fields, name) && r.fields[name] !== field
    taken && throw(ArgumentError("restart data $name: the region has another field of that name; give this one another name"))
    isnothing(known) && push!(r.register.entries, Entry(:restart, name, field, oriented))
    nothing
end
restart_data!(::Nothing, name, field; oriented=false) = nothing

# the field marked `name` with restart_data! (the face flux `phi`, a gradient `gradU`), or nothing
restart_field(r::Region, name::Symbol) = entry(r, :restart, name)

"""
    share!(region, name, field)

Offers `field`, made by the algorithm (the effective viscosity `mueff`), to the models of `region` under
`name`: a model lists `name` in its `dependencies`. Interim until the flow model owns these fields.
"""
share!(r::Region, name::Symbol, field) = (push!(r.register.entries, Entry(:shared, name, field, false)); field)
shared_field(r::Region, name::Symbol) = entry(r, :shared, name)

# a registry entry by name: a field of the region, one shared with it or state marked with restart_data!; else nothing
lookup(region, name) = haskey(region.fields, name) ? region.fields[name] :
    something(shared_field(region, name), restart_field(region, name), Some(nothing))
registry_names(r::Region) = unique((keys(r.fields)..., first.(entries(r, :shared))..., first.(entries(r, :restart))...))

# NEW SECTION. Fields carried from step to step

_carried(::Union{ScalarField,VectorField,TensorField,SymmetricTensorField,FaceScalarField,FaceVectorField}) = true
_carried(_) = false

"""
    state_fields(region)

`name => field` pairs of every field `region` carries from one step to the next: its cell and face fields, the
restart data marked with `restart_data!`, then each field the driver keeps old levels of and those
levels (`<name>_0`, `<name>_0_0`), and the values of the last solve of a midpoint scheme (`<name>_solved`). A field that is not the region's takes the name it has in the parts of the
algorithm or model that made it (`name_parts!`), or else `level<i>`, its place in the list.
"""
function state_fields(r::Region)
    list = Pair{Symbol,Any}[n => f for (n, f) ∈ pairs(r.fields) if _carried(f)]
    known(f) = findfirst(p -> p.second === f, list)
    parts = entries(r, :part)
    taken(name) = any(p -> p.first === name, list)
    add!(name, f) = (isnothing(known(f)) && push!(list, (taken(name) ? Symbol(:level, length(list) + 1) : name) => f); list[known(f)].first)
    # a cell or face field marked as restart data takes that name: the face flux is `phi`, as in OpenFOAM's files
    foreach(((n, f),) -> (i = known(f); isnothing(i) ? push!(list, n => f) : (list[i] = n => f)), entries(r, :restart))
    for (kept, suffix) ∈ ((r.history.old, :_0), (r.history.solved, :_solved)), (f, o) ∈ kept
        i = findfirst(p -> p.second === f, parts)
        name = add!(isnothing(i) ? Symbol(:level, length(list) + 1) : parts[i].first, f)
        add!(Symbol(name, suffix), o)
    end
    list
end

# names the fields of `parts` (a gradient by its result), each by its key, unless the field or the name is taken
function name_parts!(r::Region, parts::NamedTuple)
    for (n, v) ∈ pairs(parts)
        f = hasproperty(v, :result) && getproperty(v, :result) isa AbstractField ? v.result : v
        f isa AbstractField && !any(e -> e.role === :part && (e.field === f || e.name === n), r.register.entries) &&
            push!(r.register.entries, Entry(:part, n, f, false))
    end
    nothing
end

# the face fluxes the region carries and their old levels, whose sign follows the faces
function oriented_fields(r::Region)
    fluxes = Any[e.field for e ∈ r.register.entries if e.oriented]
    foreach(((φ, o),) -> any(x -> x === φ, fluxes) && push!(fluxes, o), Iterators.flatten((r.history.old, r.history.solved)))
    fluxes
end

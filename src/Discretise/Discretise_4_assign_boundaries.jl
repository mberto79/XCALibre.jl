export assign

function assign(args; region)
    names = propertynames(args)
    assignedBCs = NamedTuple{names}(map(bcs -> Tuple(bind_patches(bcs, region)), Tuple(args)))
    boundaries = get_boundaries(region.boundaries)
    for (name, assignedBC) ∈ zip(names, assignedBCs)
        validate_boundary_coverage(name, assignedBC, boundaries)
    end
    return assignedBCs
end

function validate_boundary_coverage(field_name, assigned_bcs, boundaries)
    counts = zeros(Int, length(boundaries))
    for bc in assigned_bcs
        counts[Int(patch_index(bc))] += 1
    end

    unassigned = [boundaries[id].name for id in eachindex(boundaries) if counts[id] == 0]
    repeated = [boundaries[id].name for id in eachindex(boundaries) if counts[id] > 1]
    isempty(unassigned) && isempty(repeated) && return nothing

    details = String[]
    isempty(unassigned) || push!(details, "missing $(join(unassigned, ", "))")
    isempty(repeated) || push!(details, "assigned more than once $(join(repeated, ", "))")
    throw(ArgumentError(
        "incomplete boundary assignment for field '$field_name': $(join(details, "; "))",
    ))
end

# each BC with its patch name swapped for the patch's index and faces in `mesh`, its value in the mesh float type
bind_patches(BCs, mesh) = Any[bind_patch(bc, mesh) for bc ∈ BCs]

function bind_patch(bc, mesh)
    boundaries = get_boundaries(mesh.boundaries)
    name = _patch_name(bc.patch, boundaries)
    i = findfirst(b -> b.name == name, boundaries)
    i === nothing && error(""""$name" is not a recognised boundary name""")
    bc = @set bc.patch = BoundPatch(_get_int(mesh)(i), boundaries[i].IDs_range)
    @set bc.value = adapt_value(bc.value, mesh)
end
_patch_name(name::Symbol, boundaries) = name
_patch_name(p::BoundPatch, boundaries) = boundaries[p.index].name

adapt_value(value::Number, mesh) = value_type(mesh)(value)
adapt_value(value::AbstractVector, mesh) = begin
    F = value_type(mesh)
    @assert length(value) == 3 "Vectors must have 3 components"
    SVector{3,F}(value)
end
adapt_value(value::Function, mesh) = value

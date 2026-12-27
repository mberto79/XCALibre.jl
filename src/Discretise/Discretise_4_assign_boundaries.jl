export specialise, kernel_view

# the conditions of each field bound to the patches of `mesh`; every patch takes one per field
function bind_patches(boundaries::NamedTuple, mesh)
    check_face_groups(mesh)
    bound = map(bcs -> Tuple(bind_patches(bcs, mesh)), boundaries)
    foreach((n, bcs) -> validate_boundary_coverage(n, bcs, get_boundaries(mesh.boundaries)), keys(bound), values(bound))
    foreach((n, bcs) -> validate_connections(n, bcs, mesh), keys(bound), values(bound))
    bound
end

# the operators take the mesh's face pairs on a connected patch, whatever its condition: every field names them
function validate_connections(field_name, bcs, mesh)
    boundaries = get_boundaries(mesh.boundaries)
    given = Set(boundaries[patch_index(bc)].name for bc ∈ bcs if connects(bc))
    connected = Set(p for pair ∈ connected_patches(mesh) for p ∈ pair)
    given == connected || throw(ArgumentError("field '$field_name': the mesh connects the patches " *
        "$(join(sort!(collect(connected)), ", ")), which every field gives as `Periodic(a, b)`"))
    nothing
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

# each BC with its patch name swapped for the patch's index and faces in `mesh`, its value in the mesh precision; in
# patch order, so the conditions of several fields pair patch by patch
bind_patches(BCs, mesh) = sort!(Any[bind_patch(bc, mesh) for b ∈ BCs for bc ∈ patch_conditions(b, mesh)]; by=patch_index)
patch_conditions(bc, mesh) = (bc,)

function bind_patch(bc, mesh)
    check_bc(bc)
    boundaries = get_boundaries(mesh.boundaries)
    name = _patch_name(bc.patch, boundaries)
    i = findfirst(b -> b.name == name, boundaries)
    i === nothing && error("\"$name\" is not a recognised boundary name", !has_facegroup(mesh, name) ? "" :
        ": it names interior faces, which the flow crosses. `mesh = add_baffle(mesh, :$name)` makes them a wall")
    bc = @set bc.patch = BoundPatch(_get_int(mesh)(i), boundaries[i].IDs_range)
    hasproperty(bc, :value) || return bc
    _naming_patch(bc, mesh, "") do
        @set bc.value = convert_value(_own_element(value_type(mesh), bc.value), bc.value)
    end
end
# the element of a value in its own shape (a 3-vector or a number); `specialise` then fits it to its field
const VectorValue = Union{AbstractVector,NTuple{3,Number}}
_own_element(F, v::VectorValue) = SVector{3,F}
_own_element(F, v) = F
_patch_name(name::Symbol, boundaries) = name
_patch_name(p::BoundPatch, boundaries) = boundaries[p.index].name

# NEW SECTION: field element type and kernel view

"""
    specialise(bc, E)

`bc` for a field of element type `E` (`T` on a scalar field, `SVector{3,T}` on a vector field): the
default converts the boundary value, the field `value`; `0` on a vector field becomes the zero vector.
A value of the wrong kind throws `BoundaryValueError`. A BC whose value has another name defines it.
"""
specialise(bc::AbstractBoundary, E) = hasproperty(bc, :value) ? (@set bc.value = convert_value(E, bc.value)) : bc

# a boundary value that does not fit a field of element type E, such as a non-zero number on a vector field
struct BoundaryValueError <: Exception
    value
    E::Type
end

convert_value(::Type{E}, x::Number) where E<:Number = convert(E, x)
convert_value(::Type{E}, x::Number) where E<:SVector = iszero(x) ? zero(E) : throw(BoundaryValueError(x, E))
convert_value(::Type{E}, x::VectorValue) where E<:SVector = length(x) == 3 ? E(x) : throw(BoundaryValueError(x, E))
convert_value(::Type{E}, x::VectorValue) where E<:Number = throw(BoundaryValueError(x, E))
convert_value(E, x) = x

# the BCs of field `name` specialised to its element type; a mismatch names the BC, the field and the patch
specialise(bcs::Tuple, φ, mesh, name=:field) =
    (foreach(bc -> check_bound(bc, mesh, name), bcs); _specialise(bcs, field_element(φ), mesh, name))
specialise(bcs, φ, mesh, name=:field) = bcs
specialise(bcs::NamedTuple, fields::NamedTuple, mesh) =
    NamedTuple{keys(bcs)}(map(k -> haskey(fields, k) ? specialise(bcs[k], fields[k], mesh, k) : bcs[k], keys(bcs)))
_specialise(bcs, ::Nothing, mesh, name) = bcs
_specialise(bcs, E, mesh, name) = map(bc -> _naming_patch(() -> specialise(bc, E), bc, mesh, " on field `$name`"), bcs)

# a BoundaryValueError of `f()` as an error naming the BC and its patch
function _naming_patch(f, bc, mesh, on)
    try
        f()
    catch e
        e isa BoundaryValueError || rethrow()
        patch = _patch_name(bc.patch, get_boundaries(mesh.boundaries))
        throw(ArgumentError("$(nameof(typeof(bc)))(:$patch)$on: a value $(e.value) does not fit a field of $(e.E)"))
    end
end

field_element(φ::Union{ScalarField,FaceScalarField}) = eltype(φ.values)
field_element(φ::Union{VectorField,FaceVectorField}) = SVector{3,eltype(φ.x.values)}
field_element(φ) = nothing

"""
    kernel_view(bc)

What kernels receive of `bc`; a BC with data only read outside kernels (a network) leaves it out here.
"""
kernel_view(bc::AbstractBoundary) = bc

# every BC adapts field by field, as Adapt.@adapt_structure does; kernels receive its kernel_view
Adapt.adapt_structure(to, bc::AbstractBoundary) = _adapt_fields(to, bc)
Adapt.adapt_structure(to::KernelView, bc::AbstractBoundary) = _adapt_fields(to, kernel_view(bc))
_adapt_fields(to, bc::B) where B = Base.typename(B).wrapper(ntuple(i -> adapt(to, getfield(bc, i)), Val(fieldcount(B)))...)

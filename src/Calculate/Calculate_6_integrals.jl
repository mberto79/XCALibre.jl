export surface_integral, surface_average, volume_integral, weighted_volume_integral, volume_average, total_volume

# NEW SECTION: reductions of a field on the device and over the ranks

# op over g(i) of `n` entries, `init` where there is none, on the device of `like`; the values pass through a work array of the region
function _reduce(op, g::G, n, r, like; init=zero) where G
    gk = adapt(KernelView(), g)
    T = Base.promote_op(gk, Int)
    isconcretetype(T) || throw(ArgumentError("the field must have values of one concrete type, got $T"))
    n == 0 && return init(T)
    vals = pooled(() -> KA.allocate(KA.get_backend(like), T, n), r isa Region ? r : nothing, (:integrand, T, n))
    foreach_cell(i -> (@inbounds vals[i] = gk(i)), vals)
    reduce(op, vals; init=init(T))
end
# whether cell i is in the group; every cell without one
_members(mesh, ::Nothing) = Returns(true)
_members(mesh, group::Symbol) = (k = cellgroup_index(mesh, group); groups = mesh.cell_group; i -> in_cellgroup(groups, i, k))
# what an integral is given, as a field with a value per cell or per face; names are found where a region binds them
in_cells(r, φ) = φ
on_faces(r, φ) = φ
in_cells(r, x::Union{Number,StaticVector}) = uniform(x)
on_faces(r, x::Union{Number,StaticVector}) = uniform(x)
# zero of the values of φ, and the value of φ in cell i of the one rank where i > 0
function value_like(φ)
    T = Base.promote_op((φ, i) -> φ[i], typeof(adapt(KernelView(), φ)), Int)
    T === Union{} && throw(ArgumentError("a formula cannot be evaluated" * _failing(adapt(KernelView(), φ))))
    isconcretetype(T) ? zero(T) : T <: Real ? 0.0 : throw(ArgumentError("a formula must have values of one type, got $T"))
end
# the innermost function of a formula that has no value for its arguments
_failing(φ) = ""
function _failing(p::Pointwise)
    values = Tuple{map(φ -> Base.promote_op((φ, i) -> φ[i], typeof(φ), Int), p.fields)...}
    _failing(p.f, values)
end
_failing(t, values) = ""
function _failing(t::Fields.Term, values)
    of(x) = Base.promote_op(Fields._part, typeof(x), values)
    of(t) === Union{} || return ""
    for x ∈ t.args
        inner = _failing(x, values)
        isempty(inner) || return inner
    end
    ": `$(t.f isa Fields.UniformType ? typeof(t.f).parameters[1] : t.f)` of $(join(map(of, t.args), ", "))"
end
# φ with 1 beside it, whose integral is that of the mean, and the mean from both
_with_one(x::Number) = SVector(x, one(x))
_with_one(x::StaticVector) = push(x, one(eltype(x)))
_mean((x, n)::StaticVector{2}) = x/n
_mean(s::StaticVector) = pop(s)/last(s)
value_in(r::Region, φ, i) = (refresh!(φ); _global_sum(_reduce(+, k -> φ[i], i > 0 ? 1 : 0, r, mesh(r).cells.volume), mesh(r)))

"""
    total_volume(region)

The volume of `region` (or of a mesh), on every rank of a distributed one.
"""
total_volume(r) = volume_integral(r, one(value_type(mesh(r))))

"""
    volume_integral(sim, φ; group=nothing)

`∫ φ dV` over a region, or over its cells of `group`: a number, or an `SVector` of a vector field. `φ` is a cell field, a formula of
fields ([`@field`](@ref)) or, of a simulation, the name of a field or a formula of names. `sim` may be the simulation, its region or a mesh. The sum runs on
the device; on a distributed mesh every rank calls it and gets that of the whole domain.
"""
function volume_integral(r::Union{Region,AbstractMesh}, φ; group=nothing)
    m, φ = mesh(r), in_cells(r, φ)
    V, within = m.cells.volume, _members(m, group)
    refresh!(φ)
    _global_sum(_reduce(+, i -> (x = φ[i]*V[i]; within(i) ? x : zero(x)), n_owned_cells(m), r, V), m)
end

"""
    volume_average(sim, φ; group=nothing)

The mean `∫ φ dV / ∫ dV` of a field, a formula or the name of a field, as [`volume_integral`](@ref) takes them.
"""
volume_average(r::Union{Region,AbstractMesh}, φ; group=nothing) = _mean(volume_integral(r, Pointwise(_with_one, in_cells(r, φ)); group))

"""
    weighted_volume_integral(region, φ, w)

`∫ φ w(x, y, z) dV`, the weight `w` a function of the position: `volume_integral(region, @field(φ*w(x)))` with `x` the cell centres.
"""
weighted_volume_integral(r, φ, w) = volume_integral(r, Pointwise((φ, x) -> φ*w(x...), φ, mesh(r).cells.centre))

"""
    surface_integral(sim, φ, patch; weight=Area())

`∫ φ dA` over `patch` (or a tuple of patches), or with `weight=MassFlux()` `∫ φ dṁ`, by the face flux of the flow: a number, or an `SVector` of a vector field.
`φ` is a field at the faces (`face(φ)` once bound, whose boundary values are made current), a formula of such fields and of the
face geometry `mesh(region).faces` ([`@field`](@ref)), a number, or, of a simulation, the name of a field or a formula of names, which take the
boundary values their conditions give. The sum runs on the device; every rank calls it.
"""
function surface_integral(r::Region, φ, patch::Union{Symbol,Tuple}; weight=Area())
    m, φ, w = mesh(r), on_faces(r, φ), _weights(weight, r)
    patches = patch isa Symbol ? (patch,) : patch
    boundary_values!(φ, patches)
    sums = map(patches) do p
        faces = patch_faces(r, p)
        i0 = first(faces) - 1
        _reduce(+, k -> φ[k + i0]*w[k + i0], length(faces), r, m.faces.area)
    end
    _global_sum(sum(sums), m)
end

"""
    surface_average(sim, φ, patch; weight=Area())

The mean of `φ` on `patch`, `∫ φ dA / ∫ dA`, or with `weight=MassFlux()` weighted by the face flux, as [`surface_integral`](@ref) takes them.
"""
surface_average(r::Region, φ, patch; weight=Area()) = _mean(surface_integral(r, Pointwise(_with_one, on_faces(r, φ)), patch; weight))

# MPI reduces arrays of plain numbers, not SVectors
_global_sum(x::Number, mesh) = global_sum(x, mesh)
_global_sum(x::StaticArray, mesh) = typeof(x)(global_sum(Vector(vec(x)), mesh))

"""
    maximum(region, φ; group=nothing)
    minimum(region, φ; group=nothing)
    maximum(region, φ, patch)
    minimum(region, φ, patch)

The largest and smallest value of a scalar field or formula ([`@field`](@ref)) over the cells of `region` (of its `group`), or over its faces for a
face field, or those of `patch`, on every rank: `maximum(region, @field norm(U))`.
"""
Base.maximum(r::Region, φ::AbstractField; group=nothing) = global_max(_extreme(max, typemin, r, φ, _members(mesh(r), group)), mesh(r))
Base.minimum(r::Region, φ::AbstractField; group=nothing) = global_min(_extreme(min, typemax, r, φ, _members(mesh(r), group)), mesh(r))
Base.maximum(r::Region, φ::AbstractField, patch::Symbol) = global_max(_extreme(max, typemin, r, φ, patch), mesh(r))
Base.minimum(r::Region, φ::AbstractField, patch::Symbol) = global_min(_extreme(min, typemax, r, φ, patch), mesh(r))
function _extreme(op, none, r, φ, patch::Symbol)
    φ, faces = on_faces(r, φ), patch_faces(r, patch)
    boundary_values!(φ, patch)
    i0 = first(faces) - 1
    _reduce(op, k -> φ[k + i0], length(faces), r, mesh(r).faces.area; init=none)
end
# whether φ has a value per face: known of a field, by the length of an array
has_faces(φ, m) = something(_on_faces(φ), length(φ) == length(m.faces))
_on_faces(φ) = nothing
_on_faces(::Union{FaceScalarField,FaceVectorField,FaceView,NormalGradient,StressFlux,ByCondition}) = true
_on_faces(::Union{ScalarField,VectorField,TensorField,SymmetricTensorField,Div,Grad}) = false
_on_faces(p::Pointwise) = _on_faces(p.fields...)
_on_faces(φ, others...) = @something(_on_faces(φ), _on_faces(others...), Some(nothing))
function _extreme(op, none, r, φ, within)
    m = mesh(r)
    n = has_faces(φ, m) ? length(m.faces) : n_owned_cells(m)
    refresh!(φ)
    _reduce(op, i -> (x = φ[i]; within(i) ? x : none(x)), n, r, m.cells.volume; init=none)
end

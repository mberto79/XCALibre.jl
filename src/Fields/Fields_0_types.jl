export AbstractField
export ScalarFloat, ConstantScalar, ConstantVector
export AbstractScalarField, ScalarField, FaceScalarField
export AbstractVectorField, VectorField, FaceVectorField
export AbstractTensorField, TensorField, T, SymmetricTensorField, FaceTensor
export NodeScalarField, NodeVectorField, NodeTensorField, StateField
export Pointwise, dev, dev2, symm, skew, magsqr, cross_matrix
export initialise!

struct ScalarFloat{DTYPE}
    zero::DTYPE 
end 

ScalarFloat(mesh::AbstractMesh) = ScalarFloat(zero(value_type(mesh)))
@inline (scalar::ScalarFloat{DTYPE})(v::Number) where DTYPE = DTYPE(v)

# ABSTRACT TYPES

abstract type AbstractField end
abstract type AbstractScalarField <: AbstractField end
abstract type AbstractVectorField <: AbstractField end
abstract type AbstractTensorField <: AbstractField end

Base.show(io::IO, field::AbstractField) = print(io, typeof(field).name.wrapper)

# the value beyond a connection that turns, in the axes of this side
Base.@propagate_inbounds Base.getindex(φ::AbstractField, j::Across) = rotate(j.rotation, φ[j.id])
Base.@propagate_inbounds Base.setindex!(φ::AbstractField, v, j::Across) = (φ[j.id] = rotate(j.rotation', v))

# CONSTANT FIELDS 

struct ConstantScalar{V<:Number} <: AbstractScalarField
    values::V
end
Adapt.@adapt_structure ConstantScalar
Base.getindex(s::ConstantScalar, i::Integer) = s.values


struct ConstantVector{V<:Number} <: AbstractVectorField
    x::V
    y::V
    z::V
end
Adapt.@adapt_structure ConstantVector
Base.getindex(v::ConstantVector, i::Integer) = SVector{3, eltype(v.x)}(v.x, v.y, v.z)

ConstantScalar(mesh::AbstractMesh) = ConstantScalar(zero(value_type(mesh)))
ConstantVector(mesh::AbstractMesh) = begin
    z = zero(value_type(mesh))
    ConstantVector(z, z, z)
end

# a number or a 3-vector where a field is read: the same in every cell
uniform(x) = x
uniform(c::Number) = ConstantScalar(float(c))
uniform(v::Union{NTuple{3,Number},StaticVector{3,<:Number}}) = ConstantVector(promote(float.(Tuple(v))...)...)
uniform(v::Union{Tuple,AbstractArray{<:Number}}) = throw(ArgumentError("a uniform value is a number or a vector of three, " *
    "`(0, 0, -9.81)`; got $(summary(v)): give a field for values that vary"))
# uniform values in the float type T
in_precision(T, x) = x
in_precision(T, x::AbstractFloat) = T(x)
in_precision(T, c::ConstantScalar) = ConstantScalar(in_precision(T, c.values))
in_precision(T, v::ConstantVector) = ConstantVector(map(x -> in_precision(T, x), (v.x, v.y, v.z))...)

# Handle cases where `Nothing` is passed to the constructor (e.g. in Solid constructor)
ConstantScalar(value::Nothing) = nothing
ConstantVector(value::Nothing) = nothing


# FIELDS 
"""
    ScalarField(mesh)

Values at the cell centres of `mesh`, on its backend and in its precision. The field holds its values only:
operations take the mesh from the region or the bound object (`Grad`, `Equation`, ...) they act through.
"""
struct ScalarField{VF,K<:Union{Track,Nothing}} <: AbstractScalarField
    values::VF
    track::K # its writes; none in a kernel
end
ScalarField(values::AbstractArray) = ScalarField(values, Track())
Adapt.adapt_structure(to, φ::ScalarField) = (v = adapt(to, φ.values); ScalarField(v, adapted_track(to, v, φ)))
ScalarField(mesh::AbstractMesh) = ScalarField(_zeros(mesh, length(mesh.cells)))

_zeros(mesh, n) = KernelAbstractions.zeros(_get_backend(mesh), value_type(mesh), n)

struct FaceScalarField{VF,K<:Union{Track,Nothing}} <: AbstractScalarField
    values::VF
    track::K # its writes; none in a kernel
end
FaceScalarField(values::AbstractArray) = FaceScalarField(values, Track())
Adapt.adapt_structure(to, φ::FaceScalarField) = (v = adapt(to, φ.values); FaceScalarField(v, adapted_track(to, v, φ)))
FaceScalarField(mesh::AbstractMesh) = FaceScalarField(_zeros(mesh, length(mesh.faces)))

# values at the mesh nodes, as made by `node(φ)`
struct NodeScalarField{VF,K<:Union{Track,Nothing}} <: AbstractScalarField
    values::VF
    track::K # its writes; none in a kernel
end
NodeScalarField(values::AbstractArray) = NodeScalarField(values, Track())
Adapt.adapt_structure(to, φ::NodeScalarField) = (v = adapt(to, φ.values); NodeScalarField(v, adapted_track(to, v, φ)))
NodeScalarField(mesh::AbstractMesh) = NodeScalarField(_zeros(mesh, length(mesh.nodes)))

Base.getindex(s::AbstractScalarField, i::I) where I<:Integer = begin
    s.values[i]
end
Base.setindex!(s::AbstractScalarField, x, i::I) where I<:Integer = begin
    s.values[i] = x
end
Base.length(s::AbstractScalarField) = length(s.values)
Base.eachindex(s::AbstractScalarField) = eachindex(s.values)
KA.get_backend(s::AbstractScalarField) = KA.get_backend(s.values)

# VECTOR FIELD IMPLEMENTATION

"""
    VectorField(mesh)

Cell-centre vectors of `mesh` as three `ScalarField` components `x`, `y`, `z`; the field holds no mesh.
"""
struct VectorField{S1<:ScalarField,S2,S3} <: AbstractVectorField
    x::S1
    y::S2
    z::S3
end
Adapt.adapt_structure(to, U::VectorField) = VectorField(as_one(map(c -> adapt(to, c), parts(U)))...)
VectorField(mesh::AbstractMesh) = VectorField(as_one(ntuple(_ -> ScalarField(mesh), 3))...)

struct FaceVectorField{S1<:FaceScalarField,S2,S3} <: AbstractVectorField
    x::S1
    y::S2
    z::S3
end
Adapt.adapt_structure(to, U::FaceVectorField) = FaceVectorField(as_one(map(c -> adapt(to, c), parts(U)))...)
FaceVectorField(mesh::AbstractMesh) = FaceVectorField(as_one(ntuple(_ -> FaceScalarField(mesh), 3))...)

struct NodeVectorField{S1<:NodeScalarField,S2,S3} <: AbstractVectorField
    x::S1
    y::S2
    z::S3
end
Adapt.adapt_structure(to, U::NodeVectorField) = NodeVectorField(as_one(map(c -> adapt(to, c), parts(U)))...)
NodeVectorField(mesh::AbstractMesh) = NodeVectorField(as_one(ntuple(_ -> NodeScalarField(mesh), 3))...)

Base.getindex(v::AbstractVectorField, i::Integer) = @inbounds SVector{3}(v.x[i], v.y[i], v.z[i])
Base.setindex!(v::AbstractVectorField, vec::SVector{3, T}, i::Integer) where T= begin
    # length(x) == 3 || throw("Vectors must have 3 components")
    (; x, y, z) = v
    x[i] = vec[1]
    y[i] = vec[2]
    z[i] = vec[3]
end
Base.length(v::AbstractVectorField) = length(v.x)
Base.eachindex(v::AbstractVectorField) = eachindex(v.x)
Base.copyto!(a::ScalarField, b::ScalarField) = (copyto!(a.values, b.values); a)
Base.copyto!(a::FaceScalarField, b::FaceScalarField) = (copyto!(a.values, b.values); a)
Base.copyto!(a::VectorField, b::VectorField) = (foreach(copyto!, (a.x, a.y, a.z), (b.x, b.y, b.z)); a)
Base.copyto!(a::FaceVectorField, b::FaceVectorField) = (foreach(copyto!, (a.x, a.y, a.z), (b.x, b.y, b.z)); a)
KA.get_backend(v::AbstractVectorField) = KA.get_backend(v.x)

"""
    Pointwise(f, fields...)

A field defined pointwise, `p[i] = f(fields[1][i], fields[2][i], ...)`, evaluated where it is read
(an equation's assembly, an interpolation) and never stored. [`@field`](@ref) makes one from a formula.
`f` captures numbers only; every field it reads is in `fields`.
"""
struct Pointwise{F,A<:Tuple} <: AbstractScalarField
    f::F
    fields::A
end
Adapt.@adapt_structure Pointwise
"""
    map(f, φ, fields...)

The scalar field `f(φ, ...)`, evaluated where it is read (`Pointwise`).
"""
Base.map(f, φ::AbstractField, fields::AbstractField...) = Pointwise(f, φ, fields...)
Pointwise(f, fields...) = Pointwise(f, fields)
Base.@propagate_inbounds Base.getindex(p::Pointwise, i::Integer) = p.f(_values_at(p.fields, i)...)
Base.@propagate_inbounds _values_at(fields::Tuple, i) = (first(fields)[i], _values_at(Base.tail(fields), i)...)
_values_at(::Tuple{}, i) = ()
Base.length(p::Pointwise) = length(_carrier(p))
# the first operand with a value per index (a constant has one)
_carrier(p::Pointwise) = p.fields[something(findfirst(a -> !(a isa Union{ConstantScalar,ConstantVector}), p.fields), 1)]

# TENSORFIELD IMPLEMENTATION

struct TensorField{S1,S2,S3,S4,S5,S6,S7,S8,S9} <: AbstractTensorField
    xx::S1
    xy::S2
    xz::S3
    yx::S4
    yy::S5
    yz::S6
    zx::S7
    zy::S8
    zz::S9
end
Adapt.adapt_structure(to, U::TensorField) = TensorField(as_one(map(c -> adapt(to, c), parts(U)))...)
TensorField(mesh::AbstractMesh) = TensorField(as_one(ntuple(_ -> ScalarField(mesh), 9))...)

struct NodeTensorField{S1<:NodeScalarField,S2,S3,S4,S5,S6,S7,S8,S9} <: AbstractTensorField
    xx::S1
    xy::S2
    xz::S3
    yx::S4
    yy::S5
    yz::S6
    zx::S7
    zy::S8
    zz::S9
end
Adapt.adapt_structure(to, U::NodeTensorField) = NodeTensorField(as_one(map(c -> adapt(to, c), parts(U)))...)
NodeTensorField(mesh::AbstractMesh) = NodeTensorField(as_one(ntuple(_ -> NodeScalarField(mesh), 9))...)


Base.@propagate_inbounds Base.setindex!(T::Union{TensorField,NodeTensorField}, t::SMatrix{3,3,F,9}, i::Integer) where F = begin
    T.xx[i] = t[1,1]
    T.yx[i] = t[2,1]
    T.zx[i] = t[3,1]
    T.xy[i] = t[1,2]
    T.yy[i] = t[2,2]
    T.zy[i] = t[3,2]
    T.xz[i] = t[1,3]
    T.yz[i] = t[2,3]
    T.zz[i] = t[3,3]
end

"""
    FaceTensor(K, faces)

The tensor field `K(x)` at the centres of `faces` (`mesh.faces`), evaluated where it is read: the coefficient of a
tensor `Laplacian`, an orthotropic conductivity. `K` is a function of the position (an `Orthotropic` material
property) returning an `SMatrix{3,3}`.
"""
struct FaceTensor{K,F} <: AbstractTensorField
    K::K
    faces::F
end
Adapt.@adapt_structure FaceTensor
Base.@propagate_inbounds Base.getindex(t::FaceTensor, i::Integer) = t.K(t.faces.centre[i])
Base.length(t::FaceTensor) = length(t.faces.centre)
Base.eachindex(t::FaceTensor) = eachindex(t.faces.centre)
KA.get_backend(t::FaceTensor) = KA.get_backend(t.faces.centre)
value_type(t::FaceTensor) = eltype(eltype(t.faces.centre))
# the unit normals of the faces a face tensor lives on
face_normals(t::FaceTensor) = t.faces.normal

Base.length(t::AbstractTensorField) = length(t.xx)
Base.eachindex(t::AbstractTensorField) = eachindex(t.xx)
KA.get_backend(t::AbstractTensorField) = KA.get_backend(t.xx)

value_type(f::ConstantScalar) = typeof(f.values)
value_type(f::ConstantVector) = typeof(f.x)
value_type(f::Union{ScalarField,FaceScalarField,NodeScalarField}) = value_type(f.values)
value_type(f::Union{VectorField,FaceVectorField,NodeVectorField}) = value_type(f.x)
value_type(f::AbstractTensorField) = value_type(f.xx)
value_type(::AbstractField) = nothing # of a lazy field that does not state it
value_type(p::Pointwise) = value_type(_carrier(p))

# where the values of a field live, read by the writers and describe; face fields have no MeshLocation yet
location(::AbstractField) = AtCell()
location(::Union{NodeScalarField,NodeVectorField,NodeTensorField}) = AtNode()
location(::Union{FaceScalarField,FaceVectorField}) = nothing
location(x) = nothing

# symmetric tensor: yx, zx and zy are the xy, xz and yz components themselves
struct SymmetricTensorField{S1,S2,S3,S4,S5,S6,S7,S8,S9} <: AbstractTensorField
    xx::S1
    xy::S2
    xz::S3
    yx::S4
    yy::S5
    yz::S6
    zx::S7
    zy::S8
    zz::S9
end
_symmetric(xx, xy, xz, yy, yz, zz) = SymmetricTensorField(xx, xy, xz, xy, yy, yz, xz, yz, zz)
location(S::SymmetricTensorField) = location(S.xx) # cell or node, as its components
Adapt.adapt_structure(to, S::SymmetricTensorField) = _symmetric(as_one(map(c -> adapt(to, c), parts(S)))...)
SymmetricTensorField(mesh::AbstractMesh) = _symmetric(as_one(ntuple(_ -> ScalarField(mesh), 6))...)
# the upper triangle of a symmetric matrix
Base.@propagate_inbounds Base.setindex!(S::SymmetricTensorField, t::SMatrix{3,3}, i::Integer) =
    (S.xx[i], S.xy[i], S.xz[i], S.yy[i], S.yz[i], S.zz[i]) = (t[1,1], t[1,2], t[1,3], t[2,2], t[2,3], t[3,3])

const _ComponentField = Union{VectorField,FaceVectorField,NodeVectorField,TensorField,NodeTensorField}
# the scalar fields of `f`, tensors row by row; a symmetric tensor its six independent ones (OpenFOAM's symmTensor)
parts(f::AbstractScalarField) = (f,)
parts(f::AbstractVectorField) = (f.x, f.y, f.z)
parts(f::AbstractTensorField) = (f.xx, f.xy, f.xz, f.yx, f.yy, f.yz, f.zx, f.zy, f.zz)
parts(f::SymmetricTensorField) = (f.xx, f.xy, f.xz, f.yy, f.yz, f.zz)
# the value arrays of the parts of a field, an array or each of a tuple, in order
arrays(f::AbstractField) = map(c -> c.values, parts(f))
arrays(::Union{ConstantScalar,ConstantVector}) = ()
arrays(a::AbstractArray) = (a,)
arrays(t::Tuple) = (arrays(first(t))..., arrays(Base.tail(t))...)
arrays(::Tuple{}) = ()
track(f::Union{ScalarField,FaceScalarField,NodeScalarField}) = f.track
track(f::Union{VectorField,FaceVectorField,NodeVectorField}) = f.x.track
track(f::Union{TensorField,SymmetricTensorField,NodeTensorField}) = f.xx.track
# the component names of `parts(f)`
part_names(f::AbstractVectorField) = ("x", "y", "z")
part_names(f::AbstractTensorField) = ("xx", "xy", "xz", "yx", "yy", "yz", "zx", "zy", "zz")
part_names(f::SymmetricTensorField) = ("xx", "xy", "xz", "yy", "yz", "zz")
# the zero field of the kind, size and backend of `f`
Base.zero(f::F) where F<:Union{ScalarField,FaceScalarField,NodeScalarField} = F.name.wrapper(zero(f.values))
Base.zero(f::F) where F<:_ComponentField = F.name.wrapper(as_one(map(zero, parts(f)))...)
Base.zero(S::SymmetricTensorField) = _symmetric(as_one(map(zero, parts(S)))...)

Base.@propagate_inbounds Base.getindex(T::Union{TensorField,SymmetricTensorField,NodeTensorField}, i::Integer) = begin
    Tf = eltype(T.xx.values)
    SMatrix{3,3,Tf,9}(
        T.xx[i],
        T.yx[i],
        T.zx[i],
        T.xy[i],
        T.yy[i],
        T.zy[i],
        T.xz[i],
        T.yz[i],
        T.zz[i],
        )
end



# TRANSPOSE IMPLEMENTATION

struct T{F<:AbstractField} # Needs to be abstractTensor type
    parent::F
end
Adapt.@adapt_structure T
# `transpose(gradU)` frees `T` for temperature at 0.8.0 (B11)
Base.transpose(t::AbstractTensorField) = T(t)
Base.@propagate_inbounds Base.getindex(t::T{F}, i::Integer) where F<:TensorField = begin # type calls need sorting
    T = t.parent
    Tf = eltype(T.xx.values)
    SMatrix{3,3,Tf,9}(
        T.xx[i],
        T.xy[i],
        T.xz[i],
        T.yx[i],
        T.yy[i],
        T.yz[i],
        T.zx[i],
        T.zy[i],
        T.zz[i],
        )
end

"""
    dev(A)
    dev2(A)

Deviatoric part of a tensor, `A - ⅓ tr(A) I`, and its compressible-stress form `A - ⅔ tr(A) I`, in the
precision of `A`.
"""
@inline dev(A) = A - eltype(A)(1/3)*tr(A)*I
@inline dev2(A) = A - eltype(A)(2)/3*tr(A)*I

"""
    symm(A)
    skew(A)
    magsqr(A)

Symmetric and skew-symmetric parts of a tensor, `(A + Aᵀ)/2` and `(A - Aᵀ)/2`, and its squared magnitude
`A:A`, in the precision of `A`.
"""
@inline symm(A) = (A + A')/2
@inline skew(A) = (A - A')/2
@inline magsqr(A) = sum(A .* A)

# the skew matrix [w]× of a vector, [w]× u = w × u
@inline cross_matrix(w) = SMatrix{3,3}(zero(w[1]), w[3], -w[2], -w[3], zero(w[1]), w[1], w[2], -w[1], zero(w[1]))

"""
    initialise!(field, value)
    initialise!(mesh, field, f)

Set `field` in place to `value` (a number, or 3 components for a vector field), or to `f(x, y, z)` evaluated at
each cell centre of `mesh` (`f` returns a number or an `SVector`, so that it runs on GPUs). Cases give initial
values with `Configuration(; initial=...)`; this is for code that builds fields itself.
"""
initialise!(field, value) = throw(ArgumentError("initialise!: a ScalarField or VectorField, got $(typeof(field))"))

function initialise!(v::AbstractVectorField, vec::AbstractVector)
    n = length(vec)
    v_type = eltype(v.x.values)
    if n == 3
        v.x.values .= convert(v_type, vec[1])
        v.y.values .= convert(v_type, vec[2])
        v.z.values .= convert(v_type, vec[3])
    else
        throw("Vectors should have 3 components")
    end
    nothing
end

function initialise!(s::AbstractScalarField, value::Number)
    s_type = eltype(s.values)
    if s_type <: Number
        s.values .= convert(s_type, value)
    else
        throw("ScalarFields should be initialised with numbers. The value provided is of type $(typeof(value))")
    end
    nothing
end

function initialise!(v::FaceVectorField, value::AbstractVector)
    @assert length(value) == 3 "Vectors should have 3 components"
    initialise!(v.x, value[1])
    initialise!(v.y, value[2])
    initialise!(v.z, value[3])
    nothing
end

# the function `f(x, y, z)` evaluated at the cell centres of `mesh`
function initialise!(mesh::AbstractMesh, φ::Union{ScalarField,VectorField}, func::Func) where Func<:Function
    cells = mesh.cells
    foreach_cell(φ) do i
        @inbounds c = cells[i].centre
        @inbounds φ[i] = func(c[1], c[2], c[3])
    end
    nothing
end

# NEW SECTION: ghost exchange

export exchange!

"""
    exchange!(mesh, φ)

Fills the ghost cells of `φ` with their owners' values on a distributed `mesh` (or the mesh of a
region); does nothing on a serial mesh. `φ` is a field or a tuple of fields, sent as one
message. Framework operations exchange their results themselves; call it only after a hand-written
kernel that fills a field on owned cells and is followed by a read of neighbour values.
"""
@inline exchange!(::Union{Mesh2,Mesh3}, x) = nothing

# NEW SECTION: the state of several equations

"""
    StateField((; rho, rhoU, rhoE))

Several cell fields advanced together as one unknown, the conserved state of a gas: `W[i]` is the tuple of their
values in cell `i`, `W.fields` the fields by name.
"""
struct StateField{F<:NamedTuple} <: AbstractField
    fields::F
end
Adapt.adapt_structure(to, W::StateField) = StateField(map(f -> adapt(to, f), W.fields))

Base.@propagate_inbounds Base.getindex(W::StateField, i::Integer) = map(f -> f[i], values(W.fields))
Base.@propagate_inbounds Base.setindex!(W::StateField, w::Tuple, i::Integer) = (map((f, x) -> (f[i] = x; nothing), values(W.fields), w); W)
wrote!(W::StateField; ghosts=true) = foreach(φ -> wrote!(φ; ghosts), values(W.fields))
Base.length(W::StateField) = length(first(W.fields))
Base.zero(W::StateField) = StateField(map(zero, W.fields))
Base.copyto!(a::StateField, b::StateField) = (foreach(copyto!, values(a.fields), values(b.fields)); a)
parts(W::StateField) = _flat(map(parts, values(W.fields)))
_flat(t::Tuple) = (first(t)..., _flat(Base.tail(t))...)
_flat(::Tuple{}) = ()
value_type(W::StateField) = value_type(first(W.fields))

# what two fields share when a work array of one serves the other
field_kind(φ::AbstractField) = (nameof(typeof(φ)), length(parts(φ))) # that of a formula: its values (Calculate)
field_kind(W::StateField) = map(field_kind, values(W.fields))

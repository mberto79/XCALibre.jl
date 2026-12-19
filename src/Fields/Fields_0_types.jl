export AbstractField
export ScalarFloat, ConstantScalar, ConstantVector
export AbstractScalarField, ScalarField, FaceScalarField
export AbstractVectorField, VectorField, FaceVectorField
export AbstractTensorField, TensorField, T, SymmetricTensorField
export NodeScalarField, NodeVectorField, NodeTensorField
export StrainRate, Vorticity, Dev, Dev2, Sqr, MagSqr, Pointwise, dev, dev2, symm, skew, magsqr
export _mesh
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

# Handle cases where `Nothing` is passed to the constructor (e.g. in Solid constructor)
ConstantScalar(value::Nothing) = nothing
ConstantVector(value::Nothing) = nothing


# FIELDS 
"""
    struct ScalarField{VF,M,BC} <: AbstractScalarField
        values::VF  # scalar values at cell centre
        mesh::M     # reference to mesh
        BCs::BC     # store user-provided boundary conditions
    end
"""
struct ScalarField{VF,M} <: AbstractScalarField
    values::VF  # scalar values at cell centre
    mesh::M     # reference to mesh
end
Adapt.@adapt_structure ScalarField
ScalarField(mesh::AbstractMesh) = ScalarField(_zeros(mesh, length(mesh.cells)), mesh)

_zeros(mesh, n) = KernelAbstractions.zeros(_get_backend(mesh), value_type(mesh), n)

# components of vector and tensor fields hold no mesh: adapt would copy it once per component
_cell_component(mesh) = ScalarField(_zeros(mesh, length(mesh.cells)), ())
_face_component(mesh) = FaceScalarField(_zeros(mesh, length(mesh.faces)), ())

struct FaceScalarField{VF,M} <: AbstractScalarField
    values::VF
    mesh::M
end
Adapt.@adapt_structure FaceScalarField

FaceScalarField(mesh::AbstractMesh) = FaceScalarField(_zeros(mesh, length(mesh.faces)), mesh)

# values at the mesh nodes, as made by `node(φ)`
struct NodeScalarField{VF,M} <: AbstractScalarField
    values::VF
    mesh::M
end
Adapt.@adapt_structure NodeScalarField
NodeScalarField(mesh::AbstractMesh) = NodeScalarField(_zeros(mesh, length(mesh.nodes)), mesh)
_node_component(mesh) = NodeScalarField(_zeros(mesh, length(mesh.nodes)), ())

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
    struct VectorField{S1<:ScalarField,S2,S3,M,BC} <: AbstractVectorField
        x::S1   # x-component is itself a `ScalarField`
        y::S2   # y-component is itself a `ScalarField`
        z::S3   # z-component is itself a `ScalarField`
        mesh::M
        BCs::BC
    end
"""
struct VectorField{S1<:ScalarField,S2,S3,M} <: AbstractVectorField
    x::S1
    y::S2
    z::S3
    mesh::M
    # BCs::BC
end
Adapt.@adapt_structure VectorField

VectorField(mesh::AbstractMesh) = begin
    VectorField(
        _cell_component(mesh),
        _cell_component(mesh), 
        _cell_component(mesh), 
        mesh,
        )
end

struct FaceVectorField{S1<:FaceScalarField,S2,S3,M} <: AbstractVectorField
    x::S1
    y::S2
    z::S3
    mesh::M
end
Adapt.@adapt_structure FaceVectorField
FaceVectorField(mesh::AbstractMesh) = begin
    FaceVectorField(
        _face_component(mesh),
        _face_component(mesh), 
        _face_component(mesh),
        mesh)
end

struct NodeVectorField{S1<:NodeScalarField,S2,S3,M} <: AbstractVectorField
    x::S1
    y::S2
    z::S3
    mesh::M
end
Adapt.@adapt_structure NodeVectorField
NodeVectorField(mesh::AbstractMesh) = NodeVectorField(_node_component(mesh), _node_component(mesh), _node_component(mesh), mesh)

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
KA.get_backend(v::AbstractVectorField) = KA.get_backend(v.x)

struct Sqr{N,T<:AbstractVectorField} <: AbstractTensorField
    scale::N
    parent::T 
end
Adapt.@adapt_structure Sqr

# Sqr(scale::Number, field) = Sqr(scale, field)
Sqr(field) = Sqr(1, field)

Base.getindex(vec::Sqr{N,Field}, i::I) where {N,Field<:AbstractVectorField,I<:Integer} = begin
    vi = vec.parent[i]
    vec.scale*vi*vi'
end
_mesh(field::Sqr) = _mesh(field.parent)

struct MagSqr{N,T<:AbstractField} <: AbstractScalarField
    scale::N
    parent::T 
end
Adapt.@adapt_structure MagSqr

# MagSqr(scale::Number, field) = MagSqr(scale, field)
MagSqr(field) = MagSqr(1, field)

Base.getindex(vec::MagSqr{N,Field}, i::I) where {N,Field<:AbstractField,I<:Integer} = begin
    vi = vec.parent[i]
    vec.scale*vi⋅vi
end
_mesh(field::MagSqr) = _mesh(field.parent)

"""
    Pointwise(f, fields...)

A scalar field defined pointwise, `p[i] = f(fields[1][i], fields[2][i], ...)`, evaluated where it is read
(an equation's assembly, an interpolation) and never stored: the coefficient of a term that is a formula
of other fields. `f` captures numbers only; every field it reads is in `fields`.
"""
struct Pointwise{F,A<:Tuple} <: AbstractScalarField
    f::F
    fields::A
end
Adapt.@adapt_structure Pointwise
Pointwise(f, fields...) = Pointwise(f, fields)
Base.@propagate_inbounds Base.getindex(p::Pointwise, i::Integer) = p.f(map(a -> a[i], p.fields)...)
Base.length(p::Pointwise) = length(_carrier(p))
_mesh(p::Pointwise) = _mesh(_carrier(p))
# the first operand with a value per index (a constant has one)
_carrier(p::Pointwise) = p.fields[findfirst(a -> !(a isa Union{ConstantScalar,ConstantVector}), p.fields)]

# TENSORFIELD IMPLEMENTATION

struct TensorField{S1,S2,S3,S4,S5,S6,S7,S8,S9,M} <: AbstractTensorField
    xx::S1
    xy::S2
    xz::S3 
    yx::S4 
    yy::S5 
    yz::S6 
    zx::S7 
    zy::S8
    zz::S9
    mesh::M
end
Adapt.@adapt_structure TensorField
TensorField(mesh::AbstractMesh) = begin
    TensorField(
        _cell_component(mesh),
        _cell_component(mesh),
        _cell_component(mesh),
        _cell_component(mesh),
        _cell_component(mesh),
        _cell_component(mesh),
        _cell_component(mesh),
        _cell_component(mesh),
        _cell_component(mesh),
        mesh
    )
end

struct NodeTensorField{S1<:NodeScalarField,S2,S3,S4,S5,S6,S7,S8,S9,M} <: AbstractTensorField
    xx::S1
    xy::S2
    xz::S3
    yx::S4
    yy::S5
    yz::S6
    zx::S7
    zy::S8
    zz::S9
    mesh::M
end
Adapt.@adapt_structure NodeTensorField
NodeTensorField(mesh::AbstractMesh) = NodeTensorField(ntuple(_ -> _node_component(mesh), 9)..., mesh)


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

Base.length(t::AbstractTensorField) = length(t.xx)
Base.eachindex(t::AbstractTensorField) = eachindex(t.xx)
KA.get_backend(t::AbstractTensorField) = KA.get_backend(t.xx)
_mesh(field::AbstractField) = field.mesh # catch all accessor to mesh

value_type(f::ConstantScalar) = typeof(f.values)
value_type(f::ConstantVector) = typeof(f.x)
value_type(f::Union{ScalarField,FaceScalarField,NodeScalarField}) = value_type(f.values)
value_type(f::Union{VectorField,FaceVectorField,NodeVectorField}) = value_type(f.x)
value_type(f::AbstractTensorField) = value_type(f.xx)

# where the values of a field live, read by the writers and describe; face fields have no MeshLocation yet
location(::AbstractField) = AtCell()
location(::Union{NodeScalarField,NodeVectorField,NodeTensorField}) = AtNode()
location(::Union{FaceScalarField,FaceVectorField}) = nothing

#Symmetric tensor 
struct SymmetricTensorField{S1,S2,S3,S4,S5,S6,S7,S8,S9,M} <: AbstractTensorField
    xx::S1
    xy::S2
    xz::S3 
    yx::S4 
    yy::S5 
    yz::S6 
    zx::S7 
    zy::S8
    zz::S9
    mesh::M
end
function Adapt.adapt_structure(to, S::SymmetricTensorField)
    xx = Adapt.adapt(to, S.xx)
    xy = Adapt.adapt(to, S.xy)
    xz = Adapt.adapt(to, S.xz)
    yy = Adapt.adapt(to, S.yy)
    yz = Adapt.adapt(to, S.yz)
    zz = Adapt.adapt(to, S.zz)
    mesh = Adapt.adapt(to, S.mesh)
    return SymmetricTensorField(xx, xy, xz, xy, yy, yz, xz, yz, zz, mesh)
end
# Adapt.@adapt_structure SymmetricTensorField

SymmetricTensorField(mesh::AbstractMesh) = begin
    xx = _cell_component(mesh)
    xy = _cell_component(mesh)
    xz = _cell_component(mesh)
    yy = _cell_component(mesh)
    yz = _cell_component(mesh)
    zz = _cell_component(mesh)

    #symmetric components
    yx = xy
    zx = xz 
    zy = yz
    SymmetricTensorField(xx,xy,xz,yx,yy,yz,zx,zy,zz,mesh)
end

const _MeshField = Union{ScalarField,FaceScalarField,NodeScalarField,VectorField,FaceVectorField,NodeVectorField,
    TensorField,NodeTensorField,SymmetricTensorField}
# the zero field of the kind and mesh of `f`
Base.zero(f::F) where F<:_MeshField = Base.typename(F).wrapper(_mesh(f))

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

struct Vorticity{TU, GT} <: AbstractTensorField 
    U::TU
    gradU::GT 
end
Adapt.Adapt.@adapt_structure Vorticity
_mesh(field::Vorticity) = _mesh(field.U)

Base.getindex(S::Vorticity, i::I) where {I<:Integer} = begin
    gradi = S.gradU[i]
    (gradi - gradi')/2
end

struct StrainRate{G, GT, TU} <: AbstractTensorField
    gradU::G
    gradUT::GT
    U::TU
end
Adapt.@adapt_structure StrainRate
_mesh(field::StrainRate) = _mesh(field.U)

Base.getindex(S::StrainRate, i::I) where {I<:Integer} = symm(S.gradU[i])

struct Dev{T<:AbstractTensorField} <: AbstractTensorField
    parent::T 
end
Adapt.@adapt_structure Dev 

Base.getindex(T::Dev{Tensor}, i::Idx) where {Tensor<:AbstractTensorField,Idx<:Integer} = dev(T.parent[i])

_mesh(field::Dev) = _mesh(field.parent)

# dev2 of any cell tensor `parent` (e.g. `transpose(gradU)`), evaluated on access
struct Dev2{T}
    parent::T
end
Adapt.@adapt_structure Dev2

@inline Base.getindex(T::Dev2, i::Integer) = dev2(T.parent[i])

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

# Initialise Scalar and Vector fields
"""
    function initialise!(field, value) # dummy function for documentation
        # Assign `value` to field in-place
        nothing
    end

This function will set the given `field` to the `value` provided in-place. Useful for initialising fields prior to running a simulation.

# Input arguments

- `field` specifies the field to be initialised. The field must be either a `AbractScalarField` or `AbstractVectorField`
- `value` defines the value to be set. This should be a scalar or vector (3 components) depending on the field to be modified e.g. for an `AbstractVectorField` we can specify as `value=[10,0,0]`

Note: in most cases the fields to be modified are stored within a physics model i.e. a `Physics` object. Thus, the argument `value` must fully qualify the model. For example, if we have created a `Physics` model named `mymodel` to set the velocity field, `U`, we would set the argument `field` to `mymodel.momentum.U`. See the example below.

# Example

```julia
initialise!(mymodel.momentum.U, [2.5, 0, 0])
initialise!(mymodel.momentum.p, 1.25)
```


`initialise!` also accepts a functions arguments and initialises a field by evaluating the function at each cell centre. The function should have the signature `f(x, y, z)` and it must return either a scalar or an SVector type (requirement to work on GPUs)
"""
function initialise!(field, value) # dummy function for documentation
    throw("Arguments provided for field are not of type ScalarField nor VectorField")
    nothing
end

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

function initialise!(s::ScalarField, func::Func) where Func<:Function
    cells = s.mesh.cells
    foreach_cell(s) do i
        @inbounds c = cells[i].centre
        @inbounds s[i] = func(c[1], c[2], c[3])
    end
    nothing
end

function initialise!(v::VectorField, func::Func) where Func<:Function
    cells = v.mesh.cells
    foreach_cell(v) do i
        @inbounds c = cells[i].centre
        @inbounds v[i] = func(c[1], c[2], c[3]) # func must return an SVector
    end
    nothing
end

# NEW SECTION: ghost exchange

export exchange!

"""
    exchange!(φ)

Fills the ghost cells of `φ` with their owners' values on a distributed mesh; does nothing on a
serial mesh. `φ` is a field or a tuple `(scalar, vector)`, sent as one message. Framework
operations exchange their results themselves; call it only after a hand-written kernel that
fills a field on owned cells and is followed by a read of neighbour values.
"""
@inline exchange!(x) = (exchange!(x, exchange_mesh(x)); nothing)
@inline exchange!(x, ::Union{Mesh2,Mesh3}) = nothing

exchange_mesh(x::AbstractField) = _mesh(x)
exchange_mesh(x::Tuple) = exchange_mesh(first(x))

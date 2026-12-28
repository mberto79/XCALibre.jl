export grad, face, node, Bindings, bind!

"""
    grad(φ; limited=true, buffer=nothing)
    grad(name::Symbol; limited=true)

Description of the gradient of the cell field `φ`. `bind!(b, grad(φ))` returns the bound `Grad`
with the gradient scheme, limiter and boundary conditions of `φ`; `limited=false` binds the raw
gradient (no limiter). `buffer` is the face field for the boundary values, given when they are read after
`grad!` (else the region's face work array); a gradient bound before with another buffer is an error.
With a field name it is a dependency (`dependencies(::Type{<:MySource}) = (gT = grad(:T),)`), which a source reads current
and a model refreshes (`refresh!(gT)`) before it reads it.
"""
grad(φ::AbstractField; limited::Bool=true, buffer=nothing) = GradDescription(φ, limited, buffer)
grad(name::Symbol; limited::Bool=true) = GradDescription(name, limited, nothing)
ModelFramework.registry_name(d::Union{GradDescription{Symbol},FaceDescription{Symbol}}) = d.field
Fields._described(::typeof(grad), name::Symbol) = grad(name)
Fields._described(::Type{ViscousTraction}, name::Symbol) = TractionDescription(name)

"""
    face(φ, scheme=Linear(); flux=nothing, grad=nothing, bcs, buffer=nothing)
    face(name)

Description of the face values of the cell field `φ`, a [`FaceView`](@ref) once bound: `interpolate!(φf)` then fills them. `scheme`: a mean of
the two cells (`Linear()`, `Harmonic()`, `Weighted(w)`) or a convection scheme for the face flux `flux`, with the bound gradient `grad` where
it needs one. `bcs`: the field whose boundary conditions apply (`face(Hv; bcs=U)`), those of `φ` if not given, `nothing`, or a `Pointwise` expression or a constant field the
boundary faces take; boundary faces without a condition take the cell value. `buffer`: the face field written (a new one if not given).

With the name of a field, or a formula of names (`face(@field(:p + :rho*(:U⋅:U)/2))`), it is a dependency, as `grad(:T)`: what a monitor reads on a patch.
"""
face(name::Union{Symbol,Pointwise}) = name isa Pointwise && !Fields._named(name) ? face(name, Linear()) : FaceDescription(name, Linear(), nothing, nothing, OwnConditions(), nothing)
face(φ::AbstractField, scheme=Linear(); flux=nothing, grad=nothing, bcs=OwnConditions(), buffer=nothing) =
    FaceDescription(φ, scheme, flux, grad, bcs, buffer)
struct OwnConditions end # those of the field described, if it has any

"""
    node(φ; buffer=nothing)

Description of the node values of the cell field `φ` (scalar, vector or tensor; a field of the bindings
or any other, such as a gradient). `bind!` returns the bound `NodeView`, whose `interpolate!` fills
it: each node the mean of the cells around it, across the connections of the mesh and the ranks. `buffer` is the node field written (a new one if not given).
"""
node(φ::AbstractField; buffer=nothing) = NodeDescription(φ, buffer)

"""
    div(flux; result=nothing)

Description of the divergence of the face field `flux`, or of a flux given by a formula ([`@field`](@ref)). `bind!` returns the bound `Div`; `result`
is the cell field written (a new one if not given).
"""
Base.div(flux::Union{FaceScalarField,FaceVectorField,NormalGradient,Pointwise}; result=nothing) = DivDescription(flux, result)

"""
    bind!(b::Bindings, description)

The bound object of a `grad`, `face`, `node` or `div` description. An identical earlier request returns
the same object.
"""
function bind!(b::Bindings, d::GradDescription)
    g = get!(() -> bound_grad(b, d), b.cache, _key(b, d))
    isnothing(d.buffer) || g.buffer === d.buffer || throw(ArgumentError(
        "grad($(_name(b, d.field))) is bound with another face buffer; the reader of its face values binds it first"))
    g
end

# the gradient of a description with the schemes and conditions of its field, not kept in `b`; `shared`: it may limit the raw one bound before
function bound_grad(b::Bindings, d::GradDescription; shared=true)
    s = _schemes(b, _name(b, d.field))
    limiter = d.limited ? s.limiter : NoLimiter()
    raw = limiter isa NoLimiter || !shared ? nothing : _find(b, grad(d.field; limited=false))
    Grad(d.field; b.common..., scheme=s.gradient, limiter, bcs=_face_bcs(b, OwnConditions(), d.field), raw,
        (isnothing(raw) ? _buffer(d.buffer) : (;))...)
end
_schemes(b, name) = haskey(b.common, :region) ? _field_schemes(b.common[:region], name, Schemes()) : get(b.schemes, name, Schemes()) # the defaults for a field no equation solves
function bind!(b::Bindings, d::FaceDescription)
    get!(() -> FaceView(d.field, d.scheme; b.common..., d.flux, d.grad, bcs=_face_bcs(b, d.bcs, d.field), _buffer(d.buffer)...), b.cache, _key(b, d))
end
bind!(b::Bindings, d::NodeDescription) =
    get!(() -> NodeView(d.field; b.common..., _buffer(d.buffer)...), b.cache, _key(b, d))
bind!(b::Bindings, d::DivDescription) =
    get!(() -> Div(d.flux; mesh=b.common[:mesh], _result(d.result)...), b.cache, _key(b, d))

bind!(r::Region, d) = bind!(Bindings(r), d)

_face_bcs(b, bcs::Union{Nothing,Pointwise,ConstantScalar,ConstantVector}, φ) = bcs
_face_bcs(b, other, φ) = b.boundaries[_name(b, other)]
function _face_bcs(b, ::OwnConditions, φ)
    name = _field_name(b, φ)
    isnothing(name) && return nothing
    haskey(b.boundaries, name) && return b.boundaries[name]
    solved, value = face_source(b.common[:region].models, name)
    solved === name ? nothing : FromSolved(bind!(b, face(b.fields[solved])), value)
end

_buffer(::Nothing) = (;)
_buffer(buffer) = (; buffer)
_result(::Nothing) = (;)
_result(result) = (; result)

_field_name(b::Bindings, φ) = findfirst(v -> v === φ, b.fields)
function _name(b::Bindings, φ)
    name = _field_name(b, φ)
    isnothing(name) && throw(ArgumentError("bind!: the field is none of $(join(keys(b.fields), ", ")); " *
        "bind a work field directly with Grad, FaceView or Div"))
    name
end

function _key(b::Bindings, d::GradDescription)
    name = _name(b, d.field)
    s = _schemes(b, name)
    (Grad, name, typeof(s.gradient), d.limited ? s.limiter : NoLimiter())
end
_key(b::Bindings, d::FaceDescription) = (FaceView, d.field, d.scheme, d.flux, d.grad, d.bcs, d.buffer)
_key(b::Bindings, d::DivDescription) = (Div, d.flux, d.result)
_key(b::Bindings, d::NodeDescription) = (NodeView, d.field)

# NEW SECTION: what a monitor names

"""
    Quantity(field, reads)

A `field` with the bound objects it reads, gradients and face values, made current with it by `refresh!` and `boundary_values!`.
"""
struct Quantity{F,R<:Tuple} <: AbstractField
    field::F
    reads::R
end
Adapt.adapt_structure(to::KernelView, q::Quantity) = adapt(to, q.field)
Base.broadcastable(q::Quantity) = q.field
Base.@propagate_inbounds Base.getindex(q::Quantity, i::Integer) = q.field[i]
Base.length(q::Quantity) = length(q.field)
Calculate._on_faces(q::Quantity) = Calculate._on_faces(q.field)
Calculate.refresh!(q::Quantity) = foreach(refresh!, q.reads)
Calculate.boundary_values!(q::Quantity, patch) = foreach(x -> boundary_values!(x, patch), q.reads)

# the field or formula named, of the values in the cells, or at the faces for `face(...)`
named(name::Symbol, region, reader) = _is_geometry(region, name) ? getproperty(region_mesh(region).cells, name) : dependency(name, region, nothing, reader)
function named(formula::Pointwise, region, reader)
    Fields._named(formula) || return formula
    _quantity(φ -> _in_a_cell(φ, region, reader), formula)
end
_in_a_cell(φ, region, reader) = named(φ.name, region, reader), ()
_in_a_cell(φ::GradDescription, region, reader) = (∇ = _gradient(φ, region, reader); (∇.result, (∇,)))
# the gradient a monitor shares with the algorithm, and for a query of a region that of its fields now, whatever the algorithm keeps
_gradient(d, region, reader) = dependency(d, region, Bindings(region), reader)
_gradient(d, region, ::Region) = bound_grad(Bindings(region), grad(dependency(d.field, region, nothing, region); d.limited); shared=false)
_in_a_cell(::TractionDescription, region, reader) = throw(ArgumentError("a ViscousTraction acts on a patch: integrate it over one"))
# the geometry a formula names, unless a field has the name: `:centre`, `:volume` of a cell, `:centre`, `:normal`, `:area`, `:delta` of a face
const GEOMETRY = (:centre, :volume, :normal, :area, :delta)
_is_geometry(region, name) = name ∈ GEOMETRY && isnothing(lookup(region, name))
named((; field)::FaceDescription, region, reader) = named_at_faces(field, region, reader)
function named_at_faces(name::Symbol, region, reader)
    _is_geometry(region, name) && return getproperty(region_mesh(region).faces, name)
    φ = named(name, region, reader)
    φ isa Union{ScalarField,VectorField} || _in_cells(φ) ? bind!(region, face(φ)) : φ
end
named_at_faces(formula::Pointwise, region, reader) = _quantity(φ -> _at_a_face(φ, region, reader), formula)
_at_a_face(φ, region, reader) = _with_reads(named_at_faces(φ.name, region, reader))
_at_a_face(φ::GradDescription, region, reader) =
    (∇ = _gradient(φ, region, reader); (BoundaryCell(∇.result, region_mesh(region)), (∇,)))
function _at_a_face(φ::TractionDescription, region, reader)
    ∇U = _gradient(grad(φ.velocity), region, reader)
    τ = ViscousTraction(∇U, viscosity_at_faces(region.models))
    @field($(region.models.material.rhof)*τ), (∇U,)
end
# ν + ν_t at the faces
viscosity_at_faces((; material, turbulence)) = !hasproperty(turbulence, :nutf) ? material.nuf : @field material.nuf + turbulence.nutf
_with_reads(φ) = φ, ()
_with_reads(v::FaceView) = v.result, (v,)
function _quantity(found, formula)
    reads = Union{Grad,FaceView}[]
    field = Fields.resolve(formula) do φ
        x, r = found(φ)
        append!(reads, r)
        x
    end
    Quantity(field, Tuple(unique(objectid, reads)))
end

# integrals take names, and the face values of a cell field on a patch
Calculate.in_cells(r::Region, φ::Union{Symbol,Pointwise}) = named(φ, r, r)
Calculate.on_faces(r::Region, name::Symbol) = named_at_faces(name, r, r)
Calculate.on_faces(r::Region, φ::Union{ScalarField,VectorField}) = bind!(r, face(φ))
function Calculate.on_faces(r::Region, φ::Pointwise)
    Fields._named(φ) && return named_at_faces(φ, r, r)
    _in_cells(φ) && throw(ArgumentError("the formula of an integral over a patch reads a cell field: give its face values, `bind!(region, face(φ))`"))
    φ
end

# the object bound for a description, or nothing
_find(::Nothing, d) = nothing
_find(b::Bindings, d::GradDescription) =
    isnothing(_field_name(b, d.field)) ? nothing : get(b.cache, _key(b, d), nothing)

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
ModelFramework.registry_name(d::GradDescription{Symbol}) = d.field

"""
    face(φ, scheme=Linear(); flux=nothing, grad=nothing, bcs, buffer=nothing)

Description of the face values of the cell field `φ`, a [`FaceView`](@ref) once bound: `interpolate!(φf)` then fills them. `scheme`: a mean of
the two cells (`Linear()`, `Harmonic()`, `Weighted(w)`) or a convection scheme for the face flux `flux`, with the bound gradient `grad` where
it needs one. `bcs`: the field whose boundary conditions apply (`face(Hv; bcs=U)`), those of `φ` if not given, `nothing`, or a `Pointwise` expression or a constant field the
boundary faces take; boundary faces without a condition take the cell value. `buffer`: the face field written (a new one if not given).
"""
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

Description of the divergence of the face field `flux`. `bind!` returns the bound `Div`; `result`
is the cell field written (a new one if not given).
"""
Base.div(flux::Union{FaceScalarField,FaceVectorField}; result=nothing) = DivDescription(flux, result)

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

# the gradient of a description with the schemes and conditions of its field, not kept in `b`
function bound_grad(b::Bindings, d::GradDescription)
    name = _name(b, d.field)
    s = b.schemes[name]
    limiter = d.limited ? s.limiter : NoLimiter()
    raw = limiter isa NoLimiter ? nothing : _find(b, grad(d.field; limited=false))
    Grad(d.field; b.common..., scheme=s.gradient, limiter, bcs=b.boundaries[name], raw,
        (isnothing(raw) ? _buffer(d.buffer) : (;))...)
end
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
_face_bcs(b, ::OwnConditions, φ) = (name = _field_name(b, φ); isnothing(name) ? nothing : get(b.boundaries, name, nothing))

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
    s = b.schemes[name]
    (Grad, name, typeof(s.gradient), d.limited ? s.limiter : NoLimiter())
end
_key(b::Bindings, d::FaceDescription) = (FaceView, d.field, d.scheme, d.flux, d.grad, d.bcs, d.buffer)
_key(b::Bindings, d::DivDescription) = (Div, d.flux, d.result)
_key(b::Bindings, d::NodeDescription) = (NodeView, d.field)

# the object bound for a description, or nothing
_find(::Nothing, d) = nothing
_find(b::Bindings, d::GradDescription) =
    isnothing(_field_name(b, d.field)) ? nothing : get(b.cache, _key(b, d), nothing)

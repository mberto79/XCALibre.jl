export grad, face, node, Bindings, bind!

"""
    grad(φ; limited=true, buffer=nothing)
    grad(name::Symbol; limited=true)

Description of the gradient of the cell field `φ`. `bind!(b, grad(φ))` returns the bound `Grad`
with the gradient scheme, limiter and boundary conditions of `φ`; `limited=false` binds the raw
gradient (no limiter). `buffer` is the face field for the boundary values, given when they are read after
`grad!` (else the region's face work array); a gradient bound before with another buffer is an error.
With a field name it is a dependency (`dependencies(::Type{<:MySource}) = (gT = grad(:T),)`): the
gradient the owner of the field refreshes, else one bound for and refreshed by the reader.
"""
grad(φ::AbstractField; limited::Bool=true, buffer=nothing) = GradDescription(φ, limited, buffer)
grad(name::Symbol; limited::Bool=true) = GradDescription(name, limited, nothing)
ModelFramework.registry_name(d::GradDescription{Symbol}) = d.field

"""
    face(φ; bcs=nothing, buffer=nothing)

Description of the face values of the cell field `φ`. `bind!` returns the bound `FaceView`; `bcs`
is the field whose boundary conditions apply (`face(Hv; bcs=U)`) or a `Pointwise` expression of face values
the boundary faces take; without it boundary faces take the cell value. `buffer` is the face field written (a new one if not given).
"""
face(φ::AbstractField; bcs=nothing, buffer=nothing) = FaceDescription(φ, bcs, buffer)

"""
    node(φ; buffer=nothing)

Description of the node values of the cell field `φ` (scalar, vector or tensor; a field of the bindings
or any other, such as a gradient). `bind!` returns the bound `NodeView`, whose `interpolate!` fills
it: each node the mean of the cells around it, across the periodic pairs of the bindings' boundary
conditions and the ranks. `buffer` is the node field written (a new one if not given).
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
    g = get!(() -> bound_grad(b, d), b.bound, _key(b, d))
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
    get!(() -> FaceView(d.field; b.common..., bcs=_face_bcs(b, d.bcs), _buffer(d.buffer)...), b.bound, _key(b, d))
end
bind!(b::Bindings, d::NodeDescription) =
    get!(() -> NodeView(d.field; b.common..., bcs=b.boundaries, _buffer(d.buffer)...), b.bound, _key(b, d))
bind!(b::Bindings, d::DivDescription) =
    get!(() -> Div(d.flux; mesh=b.common[:mesh], _result(d.result)...), b.bound, _key(b, d))

bind!(r::Region, d) = bind!(Bindings(r), d)

_face_bcs(b, ::Nothing) = nothing
_face_bcs(b, p::Pointwise) = p
_face_bcs(b, φ) = b.boundaries[_name(b, φ)]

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
_key(b::Bindings, d::FaceDescription) = (FaceView, d.field, d.bcs)
_key(b::Bindings, d::DivDescription) = (Div, d.flux, d.result)
_key(b::Bindings, d::NodeDescription) = (NodeView, d.field)

# the object bound for a description, or nothing
_find(::Nothing, d) = nothing
_find(b::Bindings, d::GradDescription) =
    isnothing(_field_name(b, d.field)) ? nothing : get(b.bound, _key(b, d), nothing)

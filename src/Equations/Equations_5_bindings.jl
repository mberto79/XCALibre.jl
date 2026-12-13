export grad, face, Bindings, bind!

"""
    grad(φ; limited=true, buffer=nothing)

Description of the gradient of the cell field `φ`. `bind!(b, grad(φ))` returns the bound `Grad`
with the gradient scheme, limiter and boundary conditions of `φ`; `limited=false` leaves the
limiter to the caller. `buffer` is the face field for the boundary values (a new one if not given).
"""
grad(φ::AbstractField; limited::Bool=true, buffer=nothing) = GradDescription(φ, limited, buffer)

"""
    face(φ; bcs=nothing, buffer=nothing)

Description of the face values of the cell field `φ`. `bind!` returns the bound `FaceView`; `bcs`
is the field whose boundary conditions apply (`face(Hv; bcs=U)`), without it boundary faces take
the cell value. `buffer` is the face field written (a new one if not given).
"""
face(φ::AbstractField; bcs=nothing, buffer=nothing) = FaceDescription(φ, bcs, buffer)

"""
    div(flux; result=nothing)

Description of the divergence of the face field `flux`. `bind!` returns the bound `Div`; `result`
is the cell field written (a new one if not given).
"""
Base.div(flux::Union{FaceScalarField,FaceVectorField}; result=nothing) = DivDescription(flux, result)

"""
    bind!(b::Bindings, description)

The bound object of a `grad`, `face` or `div` description. An identical earlier request returns
the same object.
"""
function bind!(b::Bindings, d::GradDescription)
    name = _name(b, d.field)
    s = b.schemes[name]
    _shared!(b, Grad, d.field, (typeof(s.gradient), s.limiter, d.limited)) do
        Grad(d.field; b.common..., scheme=s.gradient, limiter=s.limiter, bcs=b.boundaries[name],
            limited=d.limited, _buffer(d.buffer)...)
    end
end
function bind!(b::Bindings, d::FaceDescription)
    bcs = isnothing(d.bcs) ? nothing : b.boundaries[_name(b, d.bcs)]
    _shared!(b, FaceView, d.field, (d.bcs,)) do
        FaceView(d.field; b.common..., bcs, _buffer(d.buffer)...)
    end
end
bind!(b::Bindings, d::DivDescription) = _shared!(b, Div, d.flux, (d.result,)) do
    Div(d.flux; mesh=b.common[:mesh], _result(d.result)...)
end

_buffer(::Nothing) = (;)
_buffer(buffer) = (; buffer)
_result(::Nothing) = (;)
_result(result) = (; result)

function _name(b::Bindings, φ)
    for (k, v) ∈ pairs(b.fields)
        v === φ && return k
    end
    throw(ArgumentError("bind!: the field is none of $(join(keys(b.fields), ", ")); " *
        "bind a work field directly with Grad, FaceView or Div"))
end

function _shared!(make, b::Bindings, kind, field, key)
    obj = _find(b, kind, field, key)
    isnothing(obj) || return obj
    obj = make()
    push!(b.bound, (kind, field, key, obj))
    obj
end

_find(::Nothing, kind, field, key=nothing) = nothing
function _find(b::Bindings, kind, field, key=nothing)
    for (k, f, x, obj) ∈ b.bound
        k === kind && f === field && (isnothing(key) || x === key) && return obj
    end
    nothing
end

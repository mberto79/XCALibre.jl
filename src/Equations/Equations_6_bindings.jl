export grad

"""
    grad(name::Symbol; limited=true)

The gradient of the cell field of that name, in a formula of names, a feature or what a source reads (`dependencies(::Type{<:MySource}) = (gT = grad(:T),)`), with the gradient
scheme, limiter and conditions of the field; `limited=false`: without the limiter. In a function marked [`@maths`](@ref) it is `grad(φ)`, of a field or a formula.
"""
grad(name::Symbol; limited::Bool=true) = GradDescription(name, limited)
grad(φ::AbstractField; limited::Bool=true) = GradDescription(φ, limited)
Fields._described(::typeof(grad), name::Symbol) = grad(name)
Fields._described(::Type{ViscousTraction}, name::Symbol) = TractionDescription(name)

"""
    bind!(b::Bindings, grad(φ))

The bound gradient of the field `φ` of `b`, with the schemes and conditions of its name. An identical earlier request returns the same object.
"""
bind!(b::Bindings, d::GradDescription) = get!(() -> _bound_grad(b, d), b.cache, _key(b, d))
function _bound_grad(b, d)
    s = _schemes(b, _name(b, d.field))
    limiter = d.limited ? s.limiter : NoLimiter()
    raw = limiter isa NoLimiter ? nothing : get(b.cache, _key(b, grad(d.field; limited=false)), nothing) # it limits a copy
    Grad(d.field; b.common..., scheme=s.gradient, limiter, bcs=_own_conditions(b, d.field), raw)
end
_schemes(b, name) = b.common.region isa Region ? _field_schemes(b.common.region, name, Schemes()) : get(b.schemes, name, Schemes()) # the defaults for a field no equation solves
_key(b::Bindings, d::GradDescription) = (n = _name(b, d.field); s = _schemes(b, n); (Grad, n, typeof(s.gradient), d.limited ? s.limiter : NoLimiter()))

# the conditions of φ: its own, those of the solved field it follows, or none
function _own_conditions(b, φ)
    name = _field_name(b, φ)
    isnothing(name) && return nothing
    haskey(b.boundaries, name) && return b.boundaries[name]
    solved, value = isnothing(b.common.region) ? (nothing, nothing) : face_source(b.common.region.models, name)
    solved === name || isnothing(solved) ? nothing : FromSolved(_face_view(b, solved), value)
end
_face_view(b, name) = get!(() -> FaceView(b.fields[name]; b.common..., bcs=b.boundaries[name]), b.cache, (FaceView, name))

_field_name(b::Bindings, φ) = findfirst(v -> v === φ, b.fields)
_name(b::Bindings, φ) = @something(_field_name(b, φ), throw(ArgumentError("the field is none of $(join(keys(b.fields), ", "))")))

"""
    quantity_of(region, x)

What `x` stands for in `region`: the field of a name, the formula of a formula of names, `grad(:T)`; a field or a formula as it is.
"""
function quantity_of end

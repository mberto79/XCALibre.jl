module XCALibreEnzymeExt

using XCALibre
using Enzyme: Enzyme, Reverse, Const, Duplicated, autodiff, make_zero, make_zero!, set_runtime_activity
import Enzyme.EnzymeRules: inactive, inactive_type
using Adapt: Adapt, adapt
using XCALibre.StaticArrays: StaticArray
import XCALibre.Calculate: grad!, refresh!, made!
import XCALibre.Equations: residual_transpose, product!
using XCALibre.Equations: _residual!, _is_time, _face_buffer
using XCALibre.Discretise: has_cell_hook
using XCALibre.Distribute: DistributedMesh
using XCALibre.ModelFramework: unmarked
using XCALibre.TimeIntegration

# NEW SECTION: numbers held constant

# a number that is not differentiated: a GPU kernel takes no other by value. Arithmetic gives plain numbers
struct Fixed{T<:AbstractFloat} <: Real
    x::T
end
Base.float(a::Fixed) = a.x
Base.AbstractFloat(a::Fixed) = a.x
for T ∈ (:Float16, :Float32, :Float64)
    @eval Base.$T(a::Fixed) = $T(a.x)
end
Base.promote_rule(::Type{Fixed{T}}, ::Type{S}) where {T,S<:Real} = promote_type(T, S)
Base.promote_rule(::Type{Fixed{T}}, ::Type{Fixed{S}}) where {T,S} = promote_type(T, S)
for f ∈ (:+, :-, :*, :/, :^, :<, :≤, :(==), :isless, :min, :max, :mod, :rem, :div, :fld, :cld, :atan, :hypot, :copysign)
    @eval Base.$f(a::Fixed, b::Fixed) = $f(a.x, b.x)
end
for f ∈ (:-, :abs, :inv, :sqrt, :eps, :sign, :isfinite, :isinf, :isnan)
    @eval Base.$f(a::Fixed) = $f(a.x)
end
Base.round(a::Fixed, r::RoundingMode) = round(a.x, r) # of floor, ceil and trunc too
Base.:^(a::Fixed, n::Integer) = a.x^n

# a function of the user, its numbers held constant: it is given plain ones and never sees a `Fixed`
struct Held{F}
    f::F
end
(h::Held)(args...) = h.f(map(released, args)...)
released(a) = a
released(a::Fixed) = a.x
released(a::StaticArray{<:Any,<:Fixed}) = map(released, a)
inactive_type(::Type{<:Union{Fixed,Held}}) = true

# what an equation reads of numbers and conditions, its numbers fixed; the arrays stay the same
struct Fix{G}
    refreshed::G # the gradients that the equation refreshes
end
Adapt.adapt_storage(::Fix, x::AbstractFloat) = Fixed(x)
Adapt.adapt_structure(::Fix, f::F) where F<:Function = held(f)
Adapt.adapt_structure(::Fix, f::XCALibreUserFunctor) = held(f)
held(f) = isbits(f) ? Held(f) : f
Adapt.adapt_structure(to::Fix, c::Clock{T}) where T = Clock{Fixed{T}}(ntuple(i -> adapt(to, getfield(c, i)), Val(fieldcount(Clock)))...)
function Adapt.adapt_structure(to::Fix, g::Grad{S}) where S
    isnothing(g.raw) && any(h -> h === g, to.refreshed) || throw(ArgumentError(
        "no reverse pass through a gradient that the equation does not refresh itself (of a solver's `grad`, of `bindings` or a copy of a raw one)"))
    Grad{S}(g.field, g.result, g.correctors, g.mesh, adapt(to, g.limiter), g.bcs, g.buffer, g.work, adapt(to, g.clock), g.raw, g.kept)
end

# a gradient with its conditions by their types
struct TypedGrad{G,B}
    grad::G
    bcs::B
end
grad!(g::TypedGrad) = grad!(g.grad, g.bcs)
refresh!(g::TypedGrad) = g.grad.kept[] ? nothing : grad!(g)

inactive(::typeof(made!), args...; kw...) = nothing # the count of the writes of a field

# NEW SECTION: the reverse pass through a residual

struct ResidualTranspose{B,F}
    equation::B # what the residual reads, behind a reference as it holds some of it by value
    shadow::B
    R::F
    λ::F
end

function residual_transpose(e::Equation{<:AbstractScalarField})
    refuse(what) = throw(ArgumentError("equation $(e.name): no reverse pass $what"))
    any(g -> g isa FaceView, e.gradients) && refuse("through a coefficient given in the cells or as a function; give the objective as a CellSum")
    conditions = (e.bcs, map(g -> g.bcs, e.gradients)...)
    e.mesh isa DistributedMesh && refuse("on a distributed mesh")
    isempty(e.couplings) || refuse("with terms on another unknown")
    any(bcs -> any(has_cell_hook, bcs), conditions) && refuse("through a condition that gathers values per cell")
    isnothing(e.method.reference) || refuse("through a condition that reads the last $(e.name) (`Extrapolated`)")
    fixed = Fix(e.gradients)
    model = (; terms=map(t -> adapt(fixed, unmarked(t)), filter(!_is_time, e.eqn.model.terms)), sources=adapt(fixed, e.eqn.model.sources))
    equation = Ref((; e.unknown, e.mesh, bcs=adapt(fixed, e.bcs), gradients=map(g -> TypedGrad(adapt(fixed, g), adapt(fixed, g.bcs)), e.gradients),
        eqn=(; model), clock=adapt(fixed, e.clock), couplings=(), state=(; prepare=Returns(nothing)), buffer=_face_buffer(e.unknown, e.mesh)))
    ResidualTranspose(equation, make_zero(equation), zero(e.unknown), zero(e.unknown))
end

function product!(v, J::ResidualTranspose, λ)
    make_zero!(J.shadow)
    J.λ.values .= λ.values
    autodiff(set_runtime_activity(Reverse), Const(residual_of!), Const, Duplicated(J.R, J.λ), Duplicated(J.equation, J.shadow))
    v.values .= J.shadow[].unknown.values
    nothing
end
residual_of!(R, e) = (_residual!(R, e[], (), e[].buffer); nothing)

end

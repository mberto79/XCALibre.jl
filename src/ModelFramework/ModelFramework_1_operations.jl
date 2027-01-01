
# Terms and sources combine into tuple wrappers: inferred and allocation-free, no piracy on Tuple
struct TermSum{T<:Tuple}
    terms::T
end
struct SourceSum{S<:Tuple}
    sources::S
end

const AnyTerm = Union{Operator,TermSum}
const AnySource = Union{AbstractSourceTerm,SourceSum}

_terms(a::Operator) = (a,)
_terms(a::TermSum) = a.terms
_sources(s::AbstractSourceTerm) = (s,)
_sources(s::SourceSum) = s.sources

_flip(a::Operator) = (@reset a.sign = -a.sign; a)
_flip(a::TermSum) = TermSum(map(_flip, a.terms))
_flip(s::SourceSum) = SourceSum(map(_flip, s.sources))

Base.:+(a::AnyTerm, b::AnyTerm) = TermSum((_terms(a)..., _terms(b)...))
Base.:-(a::AnyTerm, b::AnyTerm) = a + _flip(b)
Base.:-(a::Union{AnyTerm,AnySource}) = _flip(a)

Base.:+(a::AnySource, b::AnySource) = SourceSum((_sources(a)..., _sources(b)...))
Base.:-(a::AnySource, b::AnySource) = a + _flip(b)

Base.:(==)(a::AnyTerm, b::AnySource) = (t = _terms(a); s = _sources(b); Model{length(t),length(s)}(t, s))
Base.:(==)(a::AnyTerm, b::Integer) = iszero(b) ? Model{length(_terms(a)),0}(_terms(a), ()) :
    throw(ArgumentError("the right-hand side of an equation is a source term or 0, got $b"))

_model_kind(::AbstractScalarField) = ScalarModel()
_model_kind(::AbstractVectorField) = VectorModel()

ModelEquation(model::Model, eqn::AbstractEquation) =
    ModelEquation(_model_kind(first(model.terms).phi), model, eqn, (), ())

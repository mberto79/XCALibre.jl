# NEW SECTION: the equation of a tensor, that of each of its components

"""
    TensorEquation

The bound equation of a tensor unknown, `Equation(Time(τ) + Divergence(phif, τ) == Source(S); region)`: a scalar equation for each
component, six for a `SymmetricTensorField`, with one matrix storage. `solve!` solves them in turn; in a `System` they are solved with the
others. Its conditions take the value of a tensor (`SMatrix{3,3}`) or a number for every component.
"""
struct TensorEquation{E<:NamedTuple}
    components::E
end
nonvalue(@nospecialize(T::Type{<:TensorEquation})) = true
solve!(e::TensorEquation; kw...) = map(e -> solve!(e; kw...), e.components)
Base.show(io::IO, e::TensorEquation) = print(io, "TensorEquation(", join(keys(e.components), ", "), ")")

function _component_equations(model, τ; name, mesh, bcs, storage, kw...)
    isempty(mesh.connections) || _joins_components("Periodic")
    names = part_names(τ)
    equations = Equation[]
    for (k, φ) ∈ enumerate(parts(τ))
        i, j = map(c -> findfirst(c, "xyz"), Tuple(names[k]))
        of_component = Model{length(model.terms),length(model.sources)}(map(t -> t.phi === τ ? (@set t.phi = φ) : t, model.terms), map(s -> _component(s, Symbol(names[k])), model.sources))
        push!(equations, _equation(of_component; name=Symbol(name, :_, names[k]), mesh, bcs=map(bc -> _component(bc, i, j), bcs),
            storage=isempty(equations) ? storage : first(equations), kw...))
    end
    TensorEquation(NamedTuple{Tuple(e.name for e ∈ equations)}(Tuple(equations)))
end
_component(s::Source{<:AbstractTensorField}, name) = @set s.field = getproperty(s.field, name)
_component(s, name) = s
_component(bc, i, j) = hasproperty(bc, :value) && bc.value isa AbstractMatrix ? (@set bc.value = bc.value[i, j]) : bc
_component(bc::Union{DirichletFunction,NeumannFunction}, i, j) = @set bc.value = ComponentOf{i,j,typeof(bc.value)}(bc.value)
_component(bc::Union{Symmetry,Slip}, i, j) = _joins_components(nameof(typeof(bc)))
_joins_components(name) = throw(ArgumentError("the components of a tensor are solved alone and take no `$name` patches, which join them"))
# a component of a tensor given as a function
struct ComponentOf{I,J,F} <: XCALibreUserFunctor
    f::F
end
@inline (c::ComponentOf{I,J})(args...) where {I,J} = _entry(c.f(args...), I, J)
@inline _entry(x, i, j) = x[i, j]
@inline _entry(x::Number, i, j) = x # for every component

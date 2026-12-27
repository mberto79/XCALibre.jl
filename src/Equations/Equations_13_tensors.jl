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
solve!(e::TensorEquation) = map(solve!, e.components)
Base.show(io::IO, e::TensorEquation) = print(io, "TensorEquation(", join(keys(e.components), ", "), ")")

function _component_equations(model, τ; name, mesh, bcs, storage, kw...)
    isempty(mesh.connections) || throw(ArgumentError("equation $name: a tensor unknown takes no `Periodic` patches"))
    names = part_names(τ)
    equations = Equation[]
    for (k, φ) ∈ enumerate(parts(τ))
        i, j = map(c -> findfirst(c, "xyz"), Tuple(names[k]))
        of_component = Model{length(model.terms),length(model.sources)}(map(t -> (@set t.phi = φ), model.terms), map(s -> _component(s, k), model.sources))
        push!(equations, _equation(of_component; name=Symbol(name, :_, names[k]), mesh, bcs=map(bc -> _component(bc, i, j), bcs),
            storage=isempty(equations) ? storage : first(equations), kw...))
    end
    TensorEquation(NamedTuple{Tuple(e.name for e ∈ equations)}(Tuple(equations)))
end
_component(s::Source{<:AbstractTensorField}, k) = @set s.field = parts(s.field)[k]
_component(s, k) = s
_component(bc, i, j) = hasproperty(bc, :value) && bc.value isa StaticMatrix ? (@set bc.value = bc.value[i, j]) : bc

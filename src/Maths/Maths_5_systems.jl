# NEW SECTION: equations solved together, and nonlinear ones

# the unknown of each equation: that of its first term that no equation before has
function _unknowns(ds)
    found = AbstractField[]
    for d ∈ ds
        φs = unique(objectid, AbstractField[t.phi for t ∈ d.terms if !(t isa Equations.Marked)])
        mine = filter(φ -> !any(ψ -> ψ === φ, found), φs)
        isempty(mine) && throw(ArgumentError("equations solved together have an unknown each: give each equation a term on its own"))
        push!(found, first(mine))
    end
    Tuple(found)
end
function system_of(self, ds, solver)
    r, φs = self.region, _unknowns(ds)
    s = _cached(r, :system, φs, map(_kinds, ds)) do
        equations = map((d, φ) -> _pose(r, φ, length(ds) == 1 ? d : _together_on(d, φ, φs)), ds, φs)
        (description=ds, system=System(equations...; solver))
    end
    all(map(===, s.description, ds)) || throw(ArgumentError("the equations of $(join((something(_name(r, φ), "a field") for φ ∈ φs), ", ")) were given another " *
        "coefficient of the same kind: a number that changes from step to step is `Δt`, `time` or a value declared with `ScalarSpec`, or is stored in a field"))
    s.system
end
# the unknown first among the terms, as an `Equation` takes them; the terms on the unknown of another are implicit, `Explicit(term)` leaves one out
function _together_on(d::Model, φ, φs)
    own, others = filter(t -> t.phi === φ, d.terms), filter(t -> t.phi !== φ, d.terms)
    marked = map(t -> !(t isa Equations.Marked) && any(ψ -> ψ === t.phi, φs) ? Implicit(t) : t, others)
    Model{length(d.terms),length(d.sources)}((own..., marked...), d.sources)
end

"""
    solve!(equation₁, equation₂, ...; solver=FieldSplit(), reference=(;))

Solves linear equations together, each for its own unknown, the unknown of the first of its terms that no equation before it has. Their terms on one another are
implicit. `solver`: as in [`System`](@ref); `reference=(p=0.0,)` sets an unknown known up to a constant.
"""
solve!(::Model, ::Model)
function apply(self, ::typeof(solve!), d₁::Model, d₂::Model, ds::Model...; solver=FieldSplit(), reference=(;))
    s = system_of(self, (d₁, d₂, ds...), solver)
    RECORDING[] || _solve_together!(s; reference)
end

"""
    newton!(equation, ...; solver=FieldSplit(), rtol=1e-8, atol=0.0, iterations=20, step=Backtracking(), linear_rtol, reference=(;))

Solves equations, nonlinear or not, together by Newton's method: coefficients, sources and what they are made from (gradients, rates) follow the unknowns in each
evaluation of the residual. Returns `(; converged, iterations, residual, linear_iterations)`.
"""
newton!
function apply(self, ::typeof(newton!), d₁::Model, ds::Model...; solver=FieldSplit(), kw...)
    s = system_of(self, (d₁, ds...), solver)
    RECORDING[] ? (; converged=true, iterations=0, residual=0.0, linear_iterations=0) : newton!(() -> _follow!(s), s; kw...)
end
# what the equations read, made from their unknowns as they now stand
_follow!((; equations)::System) = (foreach(e -> wrote!(e.unknown), equations); foreach(e -> e.state.prepare(), equations))
_solve_together!(s; kw...) = solve!(s; kw...)
_solve_together!(s::System{<:Any,FieldSplit}; reference) = newton!(() -> _follow!(s), s; iterations=1, step=Equations.FullStep(), s.blocks.rtol, reference)

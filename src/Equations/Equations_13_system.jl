export System, FieldSplit

# NEW SECTION: terms of an equation on another unknown

# the bound terms of an equation on another field `φ`, with the conditions of φ and the gradients of φ they read, refreshed
# before each use; `work` holds their balance and face fluxes when they are lagged
struct Coupling{P,T,G,W}
    φ::P
    terms::T
    bcs # untyped, as Configuration.boundaries
    gradients::G
    implicit::Bool
    work::W
end

function _couplings(terms, unknown, name, bindings, region, mesh, clock, time)
    isempty(terms) && return ()
    unknown isa AbstractScalarField && all(t -> t.phi isa AbstractScalarField, terms) || throw(ArgumentError(
        "equation $name: a term on another unknown couples scalar unknowns only"))
    b = !isnothing(bindings) ? bindings : !isnothing(region) ? Bindings(region) : throw(ArgumentError(
        "equation $name: a term on another unknown takes the schemes and boundary conditions of that field: give `region` or `bindings`"))
    implicit(t) = t isa Operator{<:Any,<:Any,<:Any,<:Coupled}
    groups = unique(t -> (objectid(t.phi), implicit(t)), collect(Any, terms))
    Tuple(map(groups) do g
        same = filter(t -> t.phi === g.phi && implicit(t) == implicit(g), terms)
        _coupling(g.phi, map(unmarked, same), implicit(g), b, region, mesh, clock, time)
    end)
end
function _coupling(φ, terms, implicit, b, region, mesh, clock, time)
    common = (; region, mesh, clock)
    other = _name(b, φ)
    schemes, bcs = b.schemes[other], specialise(b.boundaries[other], φ, mesh, other)
    ∇φ = any(t -> _reads_gradient(t, schemes), terms) ? _unknown_gradient(φ, nothing, schemes, common, bcs, b) : nothing
    terms, coefficients = _face_coefficients(terms, b, common)
    bound = map(t -> _bind_term(t, schemes, (; common..., time, ∇φ, correction=nothing, solved=1)), terms)
    Coupling(φ, bound, bcs, (coefficients..., (isnothing(∇φ) ? () : (∇φ,))...), implicit, (; balance=cell_work(region, φ), fluxes=face_work(region, φ, mesh)))
end

_balance!(R, c::Coupling, mesh, step, F; init=zero) =
    (foreach(refresh!, c.gradients); _balance!(R, c.φ, c.terms, (), c.bcs, mesh, step, F; init))

# a block of a system of the unknowns `solved`
_is_block(c, solved) = c.implicit && any(φ -> φ === c.φ, solved)

# its terms at the current values, on the right-hand side of the assembled equation
function _lag!(e, c, mesh)
    (; balance, fluxes) = c.work
    _balance!(balance, c, mesh, StepData(e.clock), fluxes)
    b, R = _b(e.eqn), balance.values
    foreach_cell(i -> @inbounds(b[i] -= R[i]), b)
end

# NEW SECTION: equations solved together

"""
    FieldSplit(; rtol=1e-3, itmax=200, memory=30)

The solver of a [`System`](@ref) that solves each equation in turn with the solver settings of its unknown (`solvers.u`, `solvers.p`; an
approximate solve, `rtol=0.1`, with `AMG()` for an elliptic one), as the preconditioner of a flexible Krylov method on all of them. The
Krylov method acts through differences of the residual, so what the matrices leave out is solved for too: the couplings, tangential
and non-orthogonal gradients, coefficients that follow the unknowns. `rtol`: the reduction of the residual; `itmax`: the most
iterations; `memory`: those between restarts, each keeping two vectors of the unknowns.

Where an equation depends strongly on the one before it, a term added to its matrix and taken off its residual, `Si(β, p) - Explicit(Si(β, p))`,
stands for the Schur complement: it changes the iterations, not the solution.
"""
@kwdef struct FieldSplit
    rtol::Float64 = 1e-3
    itmax::Int = 200
    memory::Int = 30
end

"""
    System(eqns...; solver=FieldSplit(), name, petsc_options="")

The equations of several unknowns solved together, by `solve!(system)` where they are linear and by [`newton!`](@ref)`(system)` where
they are not. Each equation keeps its own boundary conditions, relaxation, bounds and statistics. `solver` is one of:

- [`FieldSplit`](@ref)`()`: a flexible Krylov method preconditioned by a solve of each equation in turn with its own solver settings, for
  unknowns of any kind (scalar, vector) and coupled in any way.
- A `SolverSetup`, for scalar unknowns: one matrix of blocks, the coefficients of every pair of unknowns of two cells, whose off-diagonal
  blocks are the terms marked `Implicit(term)` on the unknown of another equation. A Krylov solver with `Jacobi()`, the inverse of the
  diagonal block of each cell (`atol`, `rtol` and `itmax` as in any solve; `relax` is that of each equation).

```julia
u_eqn = Equation(-Laplacian(ν, u) + Implicit(Divergence(Sfx, p; scheme=Linear())) == Source(fu); region)
p_eqn = Equation(-Laplacian(ε, p) + Implicit(Divergence(Sfx, u; scheme=Linear())) == Source(fp); region)
system = System(u_eqn, p_eqn; solver=SolverSetup(solver=Gmres(), rtol=1e-4))
solve!(system; reference=(p=0.0,))
```
"""
struct System{E,B,W}
    equations::E # by the name of their unknowns
    blocks::B # a BlockSystem, or the FieldSplit
    work::W # of `newton!`, made at its first call
end
nonvalue(@nospecialize(T::Type{<:System})) = true

_equations(e::Equation) = (e,)
_equations(e::TensorEquation) = values(e.components)
System(eqns::Union{Equation,TensorEquation}...; kw...) = _system_of(Iterators.flatten(map(_equations, eqns))...; kw...)
function _system_of(eqns::Equation...; solver::Union{SolverSetup,FieldSplit}=FieldSplit(), name=Symbol(join((e.name for e ∈ eqns), "_")), petsc_options=PETSC_OPTIONS[])
    N, meshes = length(eqns), map(mesh, eqns)
    all(m -> m === first(meshes), meshes) || throw(ArgumentError("System: its equations are on different meshes"))
    for e ∈ eqns
        _has_matrix(e) || throw(ArgumentError("System: equation $(e.name) has an explicit `integrator` and no matrix"))
        e.unknown isa AbstractScalarField || solver isa FieldSplit && e.unknown isa AbstractVectorField || throw(ArgumentError(
            "System: $(e.name) is no scalar unknown: a vector takes `solver=FieldSplit()`"))
        e.method.correctors == 0 || throw(ArgumentError("System: equation $(e.name) has `correctors`; repeat `solve!(system)` instead"))
        any(has_cell_constraint, e.bcs) && throw(ArgumentError("System: a condition of $(e.name) fixes the values of its wall cells"))
    end
    names = map(e -> e.name, eqns)
    allunique(names) && (N > 1 || solver isa FieldSplit) || throw(ArgumentError("System: give equations of two or more different unknowns, got $(join(names, ", "))"))
    solver isa FieldSplit && return System(NamedTuple{names}(map(e -> own_storage(e; petsc_options), eqns)), solver, Ref{Any}(nothing))
    solver = bound_setup(solver, float_type(first(meshes)); symmetric=false, elliptic=false)
    System(NamedTuple{names}(eqns), BlockSystem{N}(sparsity(first(eqns).eqn.equation), first(meshes), solver; petsc_options, label=String(name)), Ref{Any}(nothing))
end

"""
    solve!(system; reference=(;))

Assembles the equations of a `System` into one block matrix and solves for all their unknowns together. `reference` names
the unknowns anchored in cell 1, `(p=0.0,)`. Returns the `SolveStats` of each unknown by name.
"""
solve!(s::System{<:Any,FieldSplit}; reference=(;)) = (newton!(s; iterations=1, step=FullStep(), s.blocks.rtol, reference); map(e -> e.stats, s.equations))
function solve!(s::System; reference=(;))
    (; equations, blocks) = s
    x = blocks.x
    e1 = first(equations)
    t0, m, unknowns = device_time(e1.unknown), e1.mesh, map(e -> e.unknown, values(equations))
    _set_components!(x, unknowns)
    for (k, e) ∈ enumerate(equations)
        _keep_start!(e)
        _assemble_row!(blocks, m, k, e, unknowns, get(reference, e.name, nothing))
    end
    iterations, converged, before = solve_block!(blocks)
    foreach(((k, φ),) -> (get_component!(φ.values, x, k, length(unknowns)); exchange!(m, φ)), enumerate(unknowns))
    _set_components!(x, unknowns) # the ghost cells
    initial, final = scaled_residuals(m, before, residual_sums!(blocks))
    seconds = device_time(e1.unknown) - t0
    stats = map(NamedTuple{keys(equations)}(ntuple(identity, length(equations)))) do k
        SolveStats(initial[k], final[k], iterations, converged, seconds)
    end
    for (e, r) ∈ zip(equations, stats)
        finish_solve!(e)
        _keep!(e.state, (r,))
    end
    stats
end

_set_components!(x, fields) = foreach(((k, φ),) -> set_component!(x, φ.values, k, length(fields)), enumerate(fields))

# row k of the blocks: the equation's own matrix, then one block for each unknown of the system its terms couple it to;
# the matrix storage may be shared by the equations, so each block is taken before the next is assembled
function _assemble_row!((; matrix, b), mesh, k, e, unknowns, reference)
    N, time = length(unknowns), e.clock.time
    _assemble!(e, (), unknowns)
    apply_boundary_conditions!(mesh, e.eqn, e.bcs, nothing, time)
    setReference!(e.method.seam, reference, 1)
    _relax_matrix!(e, e.unknown, nothing)
    set_block!(matrix, _nzval(_A(e.eqn)), k, k)
    set_component!(b, _b(e.eqn), k, N)
    for c ∈ e.couplings
        _is_block(c, unknowns) || continue
        foreach(refresh!, c.gradients)
        eqn = ModelEquation(ScalarModel(), Model{length(c.terms),0}(c.terms, ()), e.eqn.equation, (), ())
        discretise!(mesh, eqn, (); e.clock)
        apply_boundary_conditions!(mesh, eqn, c.bcs, nothing, time)
        set_block!(matrix, _nzval(_A(eqn)), k, findfirst(φ -> φ === c.φ, unknowns))
        add_component!(b, _b(eqn), k, N)
    end
end

function Base.show(io::IO, ::MIME"text/plain", s::System)
    println(io, "System of ", join(keys(s.equations), ", "))
    print(io, "  solver     ", _solver_string(s.blocks))
end
_solver_string(b::BlockSystem) = "$(nameof(typeof(b.setup.solver))), $(nameof(typeof(b.setup.preconditioner))) of the cell blocks"
_solver_string(b::FieldSplit) = "a solve of each equation in turn, inside a flexible Krylov method"
Base.show(io::IO, s::System) = print(io, "System(", join(keys(s.equations), ", "), ")")

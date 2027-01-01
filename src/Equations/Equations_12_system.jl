export System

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
    ∇φ = any(t -> _reads_gradient(t, schemes), terms) ? first(_unknown_gradient(φ, nothing, schemes, common, bcs, b)) : nothing
    bound = map(t -> _bind_term(t, schemes, (; common..., time, ∇φ, correction=nothing, solved=1)), terms)
    Coupling(φ, bound, bcs, _refreshed(∇φ), implicit, (; balance=cell_work(region, φ), fluxes=face_work(region, φ, mesh)))
end

_balance!(R, c::Coupling, mesh, step, F; init=zero) =
    (foreach(grad!, c.gradients); _balance!(R, c.φ, c.terms, (), c.bcs, mesh, step, F; init))

# a block of a system of the unknowns `solved`
_is_block(c, solved) = c.implicit && any(φ -> φ === c.φ, solved)

# its terms at the current values, on the right-hand side of the assembled equation
function _lag!(e, c, mesh)
    (; balance, fluxes) = c.work
    _balance!(balance, c, mesh, StepData(e.clock), fluxes)
    b, R = _b(e.eqn), balance.values
    foreach_cell(i -> @inbounds(b[i] -= R[i]), b)
end

# NEW SECTION: block-coupled systems

"""
    System(eqns::Equation...; solver, name, petsc_options="")

The equations of several scalar unknowns solved together with `solve!(system)`: the terms marked `Implicit(term)` on the
unknown of another equation of the system are off-diagonal blocks of one matrix, whose entries hold the coefficients of
every pair of unknowns of two cells. Each equation keeps its own boundary conditions, relaxation, bounds, limits and
statistics.

`solver` is the `SolverSetup` of the block solve: a Krylov solver with `Jacobi()`, the inverse of the diagonal block of
each cell (`atol`, `rtol` and `itmax` as in any solve; `convergence` and `relax` are those of each equation).

```julia
u_eqn = Equation(-Laplacian(ν, u) + Implicit(Divergence(Sfx, p; scheme=Linear())) == Source(fu); region)
p_eqn = Equation(-Laplacian(ε, p) + Implicit(Divergence(Sfx, u; scheme=Linear())) == Source(fp); region)
system = System(u_eqn, p_eqn; solver=SolverSetup(solver=Gmres(), preconditioner=Jacobi(), convergence=1e-8, relax=1.0))
solve!(system; reference=(p=0.0,))
```
"""
struct System{E,A,V,S,SS}
    equations::E # by the name of their unknowns
    matrix::A
    b::V         # the unknowns of a cell side by side
    x::V
    seam::S      # the linear solver, serial or PETSc's
    setup::SS
end
nonvalue(@nospecialize(T::Type{<:System})) = true

function System(eqns::Equation...; solver::SolverSetup, name=Symbol(join((e.name for e ∈ eqns), "_")), petsc_options=PETSC_OPTIONS[])
    N, meshes = length(eqns), map(e -> e.mesh, eqns)
    all(m -> m === first(meshes), meshes) || throw(ArgumentError("System: its equations are on different meshes"))
    for e ∈ eqns
        _has_matrix(e) || throw(ArgumentError("System: equation $(e.name) has an explicit `integrator` and no matrix"))
        e.unknown isa AbstractScalarField || throw(ArgumentError("System: $(e.name) is a vector unknown; a system couples scalar ones"))
        e.correctors == 0 || throw(ArgumentError("System: equation $(e.name) has `correctors`; repeat `solve!(system)` instead"))
        any(has_cell_constraint, e.bcs) && throw(ArgumentError("System: a condition of $(e.name) fixes the values of its wall cells"))
    end
    names = map(e -> e.name, eqns)
    allunique(names) && N > 1 || throw(ArgumentError("System: give equations of two or more different unknowns, got $(join(names, ", "))"))
    A = BlockMatrix{N}(sparsity(first(eqns).eqn.equation))
    System(NamedTuple{names}(eqns), A, block_vector(A), block_vector(A), block_solver(first(meshes), A, solver; petsc_options, label=String(name)), solver)
end

"""
    solve!(system; reference=(;))

Assembles the equations of a `System` into one block matrix and solves for all their unknowns together. `reference` names
the unknowns anchored in cell 1, `(p=0.0,)`. Returns the `SolveStats` of each unknown by name.
"""
function solve!(s::System; reference=(;))
    (; equations, matrix, b, x, setup) = s
    e1 = first(equations)
    t0, m, unknowns = device_time(e1.unknown), e1.mesh, map(e -> e.unknown, values(equations))
    _set_components!(x, unknowns)
    for (k, e) ∈ enumerate(equations)
        _save_presolve!(e)
        _assemble_row!(s, m, k, e, unknowns, get(reference, e.name, nothing))
    end
    before = residual_sums!(s.seam, matrix, b, x)
    iterations, converged = solve_block!(s.seam, matrix, b, x, setup)
    foreach(((k, φ),) -> (get_component!(φ.values, x, k, length(unknowns)); exchange!(m, φ)), enumerate(unknowns))
    _set_components!(x, unknowns) # the ghost cells
    initial, final = scaled_residuals(m, before, residual_sums!(s.seam, matrix, b, x))
    seconds = device_time(e1.unknown) - t0
    stats = map(NamedTuple{keys(equations)}(ntuple(identity, length(equations)))) do k
        SolveStats(initial[k], final[k], iterations, converged, seconds)
    end
    for (e, r) ∈ zip(equations, stats)
        _apply_bounds!(e.bounds, e)
        _limit!(e.limit, e.unknown)
        e.state.relaxable = e.relaxation isa Explicit
        _keep!(e.state, (r,))
    end
    stats
end

_set_components!(x, fields) = foreach(((k, φ),) -> set_component!(x, φ.values, k, length(fields)), enumerate(fields))

# row k of the blocks: the equation's own matrix, then one block for each unknown of the system its terms couple it to;
# the matrix storage may be shared by the equations, so each block is taken before the next is assembled
function _assemble_row!(s, mesh, k, e, unknowns, reference)
    (; matrix, b) = s
    N, time = length(unknowns), e.clock.time
    _assemble!(e, (), unknowns)
    apply_boundary_conditions!(mesh, e.eqn, e.bcs, nothing, time)
    setReference!(e.seam, reference, 1)
    _relax_matrix!(e, e.unknown, nothing)
    set_block!(matrix, _nzval(_A(e.eqn)), k, k)
    set_component!(b, _b(e.eqn), k, N)
    for c ∈ e.couplings
        _is_block(c, unknowns) || continue
        foreach(grad!, c.gradients)
        eqn = ModelEquation(ScalarModel(), Model{length(c.terms),0}(c.terms, ()), e.eqn.equation, (), ())
        discretise!(mesh, eqn, (); e.clock)
        apply_boundary_conditions!(mesh, eqn, c.bcs, nothing, time)
        set_block!(matrix, _nzval(_A(eqn)), k, findfirst(φ -> φ === c.φ, unknowns))
        add_component!(b, _b(eqn), k, N)
    end
end

function Base.show(io::IO, ::MIME"text/plain", s::System)
    println(io, "System of ", join(keys(s.equations), ", "), " (blocks of $(length(s.equations))×$(length(s.equations)))")
    print(io, "  solver     $(nameof(typeof(s.setup.solver))), $(nameof(typeof(s.setup.preconditioner))) of the cell blocks")
end
Base.show(io::IO, s::System) = print(io, "System(", join(keys(s.equations), ", "), ")")

export solve!, assemble!, relax_matrix!, linsolve!, relax!, bound!

Base.:-(g::Grad) = Source(g, -1)

"""
    solve!(eqn; reference=nothing)
    solve!(eqn, source; reference=nothing)

Assembles and solves the bound equation `eqn` in this order: (pre-solve copies),
assembly (with the explicit face fluxes of its terms), boundary conditions, reference value, matrix
relaxation, cell constraints, preconditioner, linear solve; then the bounds and limits of the unknown. A
pressure equation bound with `correctors = n` runs the sequence `n + 1` times, refreshing its gradient before
each pass. A vector unknown is solved component by component.

`source` is an extra explicit source of this solve of a vector unknown only, added at assembly and
removed from the right-hand side after the last component: `solve!(U_eqn, -∇p)`. `reference` anchors cell 1
to that value: its diagonal is doubled and diagonal × `reference` added to its right-hand side.

Returns the `SolveStats` of the solve: a tuple with one per solved component for a vector unknown (x
and y on a 2D mesh, whose z component is not solved), those of the last pass for a pressure equation
with correctors (every pass is kept in the log).
"""
solve!(e::Equation; reference=nothing) = (_need_matrix(e); _solve!(e, (), reference))
solve!(e::Equation{<:AbstractVectorField}, source::AbstractSourceTerm; reference=nothing) =
    _solve!(e, (source,), reference)

function _solve!(e::Equation{<:AbstractScalarField}, extra, reference)
    _save_presolve!(e)
    stats = _pass!(e, extra, reference)
    for _ ∈ 1:e.correctors
        stats = _pass!(e, extra, reference)
    end
    _apply_bounds!(e.bounds, e)
    _limit!(e.limit, e.unknown)
    e.state.relaxable = e.relaxation isa Explicit
    stats
end

# one linear solve, kept in the history: a pressure equation with correctors makes several
function _pass!(e, extra, reference)
    t0 = device_time(e.unknown)
    _corrector_pass!(e)
    assemble_system!(e, extra; reference)
    stats = _stats(_linear_solve!(e, e.unknown, nothing), e, t0)
    _keep!(e.state, (stats,))
    stats
end

# the system that a scalar equation solves, with its conditions, reference value and relaxation
assemble_system!(e::Equation{<:AbstractScalarField}, extra=(); kw...) =
    (_assemble!(e, extra); _component_system!(e, e.unknown, nothing, true; kw...))

function _solve!(e::Equation{<:AbstractVectorField}, extra, reference)
    t0 = device_time(e.unknown)
    U = e.unknown
    _assemble!(e, extra)
    results = _finish_components(e.seam, e, _components!(e, U, Val(length(e.stats))))
    foreach(s -> _remove_source!(e, s), extra)
    seconds = device_time(U) - t0
    stats = map(r -> SolveStats(r..., seconds), results)
    _keep!(e.state, stats)
    stats
end

_component!(e, φ, dir, first) = (_component_system!(e, φ, dir, first); _component_solve!(e.seam, e, φ, dir))

# the assembled matrix and right-hand side with what each component adds: conditions, reference value and relaxation
function _component_system!(e, φ, dir, first; reference=nothing, relaxation=e.relaxation)
    m = e.mesh
    first || unstash!(e.eqn.equation.assembled, _nzval(_A(e.eqn)))
    apply_boundary_conditions!(m, e.eqn, e.bcs, dir, e.clock.time)
    setReference!(e.seam, reference, 1)
    _relax_matrix!(relaxation, e, φ, dir)
    cell_constraints!(e.eqn, e.bcs, m)
    first && _update_preconditioner!(e)
end

# the z component of a 2D mesh is not solved and has no statistics
_components!(e, U, ::Val{2}) = (_component!(e, U.x, XDir(), true), _component!(e, U.y, YDir(), false))
_components!(e, U, ::Val{3}) = (_components!(e, U, Val(2))..., _component!(e, U.z, ZDir(), false))

# (initial, final residual, iterations, converged) of each component; distributed seams (extended in
# Distribute) return local residual sums, reduced with one all-reduce for all components
_component_solve!(seam, e, φ, dir) = _linear_solve!(e, φ, dir)
_linear_solve!(e, φ, dir, solve! = solve_system!; kwargs...) = solve!(e.mesh, e.seam, e.setup, φ, dir; kwargs...)
_finish_components(seam, e, results) = results

_update_preconditioner!(e::Equation) = _update_preconditioner!(e.seam, e)
_update_preconditioner!(eqn::ModelEquation, e) = update_preconditioner!(eqn.preconditioner, e.mesh)
_update_preconditioner!(seam, e) = nothing # the distributed solver preconditions itself

"""
    assemble!(eqn)

Assembles the terms and sources of the bound equation `eqn` into its matrix and right-hand side
(boundary conditions not included), after computing the gradients the equation bound for its terms.
"""
assemble!(e::Equation) = _assemble!(e, ())
_need_matrix(e) = _has_matrix(e) || throw(ArgumentError("equation $(e.name) is bound with an explicit integrator and has no " *
    "matrix: advance it with `advance!`"))
function _assemble!(e, extra, solved=())
    _need_matrix(e)
    m = e.mesh
    _refresh!(e, m)
    discretise!(m, e.eqn, e.old; rho_prev=e.rho_old, e.clock, extra)
    foreach(c -> _is_block(c, solved) || _lag!(e, c, m), e.couplings)
end
# what its terms and sources read, made from the current fields
function _refresh!(e, mesh)
    foreach(grad!, e.gradients)
    cell_sources!(e.eqn.model.sources, e.bcs, mesh)
    update_sources!(e.eqn.model.sources, e.clock)
end

"""
    relax_matrix!(eqn)

Applies the matrix relaxation of `eqn` (`DiagonalDominance()` or `Implicit()`) to its assembled
scalar matrix; `Explicit()` equations and those bound with `relaxation=nothing` are not changed.
"""
relax_matrix!(e::Equation{<:AbstractScalarField}) = _relax_matrix!(e, e.unknown, nothing)

_relax_matrix!(e, φ, dir) = _relax_matrix!(e.relaxation, e, φ, dir)
_relax_matrix!(::DiagonalDominance, e, φ, dir) =
    implicit_relaxation_diagdom!(e.eqn, φ.values, e.setup.relax, dir)
_relax_matrix!(::Implicit, e, φ, dir) = implicit_relaxation!(e.eqn, φ.values, e.setup.relax, dir)
_relax_matrix!(::Union{Explicit,Nothing}, e, φ, dir) = nothing

"""
    linsolve!(eqn)

Solves the assembled scalar equation `eqn` with its solver settings and returns its `SolveStats`.
"""
function linsolve!(e::Equation{<:AbstractScalarField})
    _need_matrix(e)
    t0 = device_time(e.unknown)
    _update_preconditioner!(e)
    _stats(_linear_solve!(e, e.unknown, nothing), e, t0)
end

"""
    relax!(eqn; final=false)

Explicit relaxation of the unknown of an `Explicit()` equation towards its copy before the last
`solve!`, `φ ← φ₀ + α(φ - φ₀)`, `α` being `relax` of its solver settings, or the equation's
`final_relax` (default 1) for the final corrector of a step (`final=true`). Pointwise on owned and ghost cells,
so a distributed unknown keeps current ghosts without an exchange. With `α = 1` the solution is kept as it is.
"""
function relax!(e::Equation; final=false)
    _need_matrix(e)
    e.relaxation isa Explicit || throw(ArgumentError(
        "relax!($(e.name)): only an equation bound with relaxation=Explicit() is relaxed explicitly; " *
        "$(nameof(typeof(e.relaxation)))() relaxes its matrix inside solve!"))
    e.state.relaxable || throw(ArgumentError(
        "relax!($(e.name)): no solve! since the last relax! (or none yet); the pre-solve copy is stale"))
    α = final ? oftype(e.setup.relax, e.final_relax) : e.setup.relax
    φ, φ⁰ = e.unknown.values, e.presolve
    isone(α) || (@. φ = φ⁰ + α*(φ - φ⁰))
    e.state.relaxable = false
    nothing
end

function _save_presolve!(e::Equation)
    x, ref, pv = e.presolve, e.reference, e.unknown.values
    isnothing(x) || (@. x = pv)
    isnothing(ref) || ref === x || (@. ref = pv)
    nothing
end

function _corrector_pass!(e::Equation)
    isnothing(e.correction) || grad!(e.grad)
    e.correctors > 0 && !isnothing(e.reference) && (@. e.reference = e.unknown.values)
    nothing
end

_apply_bounds!(::Nothing, e) = nothing
_apply_bounds!(::NeighbourAverage, e) = bound!(e.mesh, e.unknown, _has_matrix(e) ? e.eqn.equation.Fx : e.stepper.residual.values)

_limit!(::Nothing, phi) = nothing
_limit!((lo, hi), phi) = clamp!(phi.values, lo, hi)

function _remove_source!(e::Equation{<:AbstractVectorField}, s)
    (; bx, by, bz) = e.eqn.equation
    launch!(_remove_vector_source!, length(bx), e.mesh.cells, s.sign, s.field, bx, by, bz)
end

@kernel function _remove_vector_source!(cells, sign, f, bx, by, bz)
    i = @index(Global)
    @inbounds begin
        (; volume) = cells[i]
        calc = sign*f[i]*volume
        bx[i] -= calc[1]
        by[i] -= calc[2]
        bz[i] -= calc[3]
    end
end

_keep!(s::EquationState, stats) = (s.stats = stats; s.logged && push!(s.history, stats); nothing)
_stats(result, e, t0) = SolveStats(result..., device_time(e.unknown) - t0)

# NEW SECTION: bounds

"""
    bound!(mesh, field, work=similar(field.values))

Replaces negative values of `field` on `mesh` by the average of the positive values of their neighbours
(read from a copy in `work`), then exchanges ghost cells.
"""
function bound!(mesh, field, work=similar(field.values))
    (; values) = field
    (; cells, cell_neighbours) = mesh
    # Jacobi update: every cell reads its neighbours from the unbounded copy in `work`,
    # so the result does not depend on the order in which cells are bounded.
    copyto!(work, values)
    launch!(_bound!, length(values), values, work, cells, cell_neighbours)
    # a ghost cell sees only part of its neighbours, so it takes its owner's bounded value
    exchange!(mesh, field)
end

@kernel function _bound!(values, unbounded, cells, cell_neighbours)
    i = @index(Global)

    sum_flux = zero(eltype(values))
    sum_area = 0
    average = zero(eltype(values))
    @uniform mzero = eps(eltype(values)) # machine zero

    @inbounds begin
        for fi ∈ cells[i].faces_range
            cID = cell_neighbours[fi]
            sum_flux += max(unbounded[cID], mzero) # bounded sum
            sum_area += 1
        end
        average = sum_flux/sum_area

        vi = unbounded[i]
        values[i] = max(
            max(
                vi,
                average*signbit(vi)
            ),
            mzero
        )
    end
end

# NEW SECTION: cell views and face fluxes of a solved equation

Solve.diagonal(e::Equation) = diagonal(e.eqn)
Solve.row_sum(e::Equation) = row_sum(e.eqn)
Solve.neighbour_sum(e::Equation, φ) = neighbour_sum(e.eqn, φ)
Solve.rhs(e::Equation) = rhs(e.eqn)

"""
    add_flux!(flux, term, eqn::Equation; fixed=())

Adds the face flux of the bound Laplacian `term` of the solved equation `eqn` at its unknown's values: the
laws and connections of `eqn`'s conditions at its clock's time, lagged values from the cell values before the
solve; `fixed` the conditions whose `fixes_value` keeps a lagged law from changing the flux (the velocity's).
"""
Calculate.add_flux!(flux, term, e::Equation; fixed=()) =
    add_flux!(flux, term, e.mesh, e.bcs, e.clock.time; previous=e.reference, fixed)

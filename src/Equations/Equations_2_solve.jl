export solve!, assemble!, relax_matrix!, linsolve!, relax!, bound!, add_flux!

Base.:-(g::Grad) = Source(g, -1)

"""
    solve!(eqn; reference=nothing)
    solve!(eqn, source; reference=nothing)

Assembles and solves the bound equation `eqn` in this order: (pre-solve copies),
assembly (with the explicit face fluxes of its terms), boundary conditions, reference value, matrix
relaxation, cell constraints, preconditioner, linear solve; then the bounds and limits of the unknown. A
pressure equation bound with `correctors = n` runs the sequence `n + 1` times, refreshing its gradient before
each pass. The components of a vector unknown share one matrix.

`source` is an extra explicit source of this solve of a vector unknown only, added at assembly and
removed from the right-hand side after the solve: `solve!(U_eqn, -∇p)`. `reference` anchors cell 1
to that value: its diagonal is doubled and diagonal × `reference` added to its right-hand side.

Returns the `SolveStats` of the solve: a tuple with one per solved component for a vector unknown (x
and y on a 2D mesh, whose z component is not solved), those of the last pass for a pressure equation
with correctors (every pass is kept in the log).
"""
solve!(e::Equation; reference=nothing) = (_need_matrix(e); _solve!(e, (), reference))
solve!(e::Equation{<:AbstractVectorField}, source::AbstractSourceTerm; reference=nothing) =
    _solve!(e, (source,), reference)

function _solve!(e::Equation{<:AbstractScalarField}, extra, reference)
    _keep_start!(e.method.relaxation, e.unknown)
    stats = _pass!(e, extra, reference, _renews(e))
    for _ ∈ 1:e.method.correctors
        stats = _pass!(e, extra, reference, false)
    end
    finish_solve!(e)
    stats
end

# what follows every solve of a scalar unknown
function finish_solve!(e)
    foreach(b -> apply_bound!(b, e), e.bounds)
    _note_solve!(e.method.relaxation)
    note_solved!(e)
end
note_solved!(e) = (Fields.wrote!(e.unknown); e.state.track.writes += 1; e.state.solved_at = _writes(e.unknown); nothing)
_writes(φ) = (t = Fields.track(φ); isnothing(t) ? 0 : t.writes)
# the values a solve starts from: read by the relaxation, and by the patches of Extrapolated before each pass
_keep_start!(e) = (_keep_start!(e.method.relaxation, e.unknown); _keep_reference!(e))
_keep_reference!(e) = isnothing(e.method.reference) || (e.method.reference .= e.unknown)
_keep_start!(relaxation, φ) = nothing
_keep_start!(r::FieldRelaxation, φ) = (r.start .= φ; nothing)
_note_solve!(relaxation) = nothing
_note_solve!(r::FieldRelaxation) = (r.solved = true; nothing)

# a diffusion matrix changes little within a stage of a step, and by the weights of the scheme between stages: its
# preconditioner is made at the first solve of a stage, and at each solve where the clock stands still
function _renews(e)
    (; step, time) = e.clock
    kept = step > 0 && e.state.prepared == time && all(t -> _kind(t) ∈ (:Time, :Laplacian, :FaceFlux), e.eqn.model.terms)
    e.state.prepared = time
    !kept
end

# one linear solve, kept in the history: a pressure equation with correctors makes several
function _pass!(e, extra, reference, renew)
    t0 = device_time(e.unknown)
    _keep_reference!(e)
    assemble_system!(e, extra; reference)
    stats = _stats(_linear_solve!(e, e.unknown, nothing; renew), e, t0)
    _keep!(e.state, (stats,))
    Fields.wrote!(e.unknown)
    stats
end

# the system that an equation solves, with its conditions, reference value and relaxation
assemble_system!(e::Equation, extra=(); kw...) =
    (_assemble!(e, extra); _condition!(e; kw...))

function _solve!(e::Equation{<:AbstractVectorField}, extra, reference)
    t0 = device_time(e.unknown)
    U = e.unknown
    assemble_system!(e, extra)
    results = solve_components!(solve_system!, mesh(e), e.method.seam, e.method.setup, U, Val(length(e.stats)))
    _remove_turned!(e)
    foreach(s -> _remove_source!(e, s), extra)
    seconds = device_time(U) - t0
    stats = map(r -> SolveStats(r..., seconds), results)
    _keep!(e.state, stats)
    note_solved!(e)
    stats
end

# what the solve took on its right-hand side beyond a connection that turns
_remove_turned!(e) = _remove_turned!(turned_pairs(e.eqn.equation), e)
_remove_turned!(::Nothing, e) = nothing
_remove_turned!((; rest), e) = pair_sum!(s -> -rest[_own_face(s)], rhs(e), mesh(e))

# conditions, reference value and relaxation, in the assembled matrix and right-hand side
function _condition!(e; reference=nothing, relaxation=e.method.relaxation)
    m = mesh(e)
    apply_boundary_conditions!(m, e.eqn, e.bcs, e.clock.time)
    setReference!(e.method.seam, reference, 1)
    _relax_matrix!(relaxation, e)
    cell_constraints!(e.eqn, e.bcs, m, e.clock.time)
    _update_preconditioner!(e)
end

# (initial, final residual, iterations, converged)
_linear_solve!(e, φ, dir, solve! = solve_system!; setup=e.method.setup, kwargs...) = solve!(mesh(e), e.method.seam, setup, φ, dir; kwargs...)

_update_preconditioner!(e::Equation) = _update_preconditioner!(e.method.seam, e)
_update_preconditioner!(eqn::ModelEquation, e) = update_preconditioner!(eqn.preconditioner, mesh(e))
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
    m = mesh(e)
    _refresh!(e, m)
    discretise!(m, e.eqn, e.levels.old; rho_prev=e.levels.coefficient, e.clock, extra, face_values=e.method.sources)
    foreach(c -> _is_block(c, solved) || _lag!(e, c, m), e.couplings)
end
# what its terms and sources read, made from the current fields
function _refresh!(e, mesh)
    e.state.prepare()
    foreach(refresh!, e.gradients)
    cell_sources!(e.eqn.model.sources, e.bcs, mesh, e.clock.time)
end

"""
    relax_matrix!(eqn)

Applies the matrix relaxation of `eqn` (`DiagonalDominance()` or `MatrixRelaxation()`) to its assembled
scalar matrix; equations with `FieldRelaxation()` or none are not changed.
"""
relax_matrix!(e::Equation{<:AbstractScalarField}) = _relax_matrix!(e.method.relaxation, e)

_relax_matrix!(::DiagonalDominance, e) = implicit_relaxation_diagdom!(e.eqn, get_values(e.unknown, nothing), e.method.setup.relax)
_relax_matrix!(::MatrixRelaxation, e) = implicit_relaxation!(e.eqn, get_values(e.unknown, nothing), e.method.setup.relax)
_relax_matrix!(::Union{FieldRelaxation,Nothing}, e) = nothing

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

Relaxation of the unknown of an equation with `FieldRelaxation()` towards its copy before the last
`solve!`, `φ ← φ₀ + α(φ - φ₀)`, `α` being `relax` of its solver settings; the final corrector of a step (`final=true`)
is not relaxed. On owned and ghost cells alike, so a distributed unknown keeps current ghosts without an exchange.
"""
relax!(e::Equation; final=false) = (_need_matrix(e); _relax!(e.method.relaxation, e, final))
_relax!(r, e, final) = throw(ArgumentError("relax!($(e.name)): only an equation bound with relaxation=FieldRelaxation() is " *
    "relaxed after its solve; $(_relaxation_string(r)) acts on its matrix inside solve!"))
function _relax!(r::FieldRelaxation, e, final)
    r.solved || throw(ArgumentError(
        "relax!($(e.name)): no solve! since the last relax! (or none yet); the copy of the unknown before it is stale"))
    α, φ, φ⁰ = e.method.setup.relax, e.unknown, r.start
    final || isone(α) || (@. φ = φ⁰ + α*(φ - φ⁰))
    r.solved = false
    nothing
end

# keeps the unknown of `e` within one of its bounds after a solve
apply_bound!(::NeighbourAverage, e) = bound!(mesh(e), e.unknown, _has_matrix(e) ? e.eqn.equation.R : e.method.residual.values)
apply_bound!(::FluxCorrected, e) = nothing # kept by its fluxes
apply_bound!((lo, hi)::Tuple{Any,Any}, e) =
    (φ = e.unknown; @. φ = clamp(φ, $(_limit_value(lo)), $(_limit_value(hi))); nothing)
# a limit is a number or a formula of cell fields
_limit_value(x) = x
_limit_value(x::Formula) = Base.broadcastable(x)

function _remove_source!(e::Equation{<:AbstractVectorField}, s)
    (; bx, by, bz) = e.eqn.equation
    launch!(_remove_vector_source!, length(bx), mesh(e).cells, s.sign, s.field, bx, by, bz)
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
    bound!(mesh, field, average=similar(field.values))

Replaces the negative values of `field` on `mesh` by the average of the positive values of their neighbours, those
across a connection included, then exchanges ghost cells. `average` holds that of the neighbours.
"""
function bound!(mesh, field, average=similar(field.values))
    small = eps(eltype(field.values))
    if foreach_sum(i -> @inbounds(Int32(field[i] < small)), Int32(0), field) > 0
        # the neighbours are read before any cell changes, so the result does not depend on the order of the cells
        neighbour_sum!((d, i, j) -> SVector(max(field[j], small), one(small)), average, mesh; init=x -> zero(SVector{2,typeof(x)}), last=(s, i) -> s[1]/max(s[2], one(small)))
        foreach_cell(i -> @inbounds(field[i] = max(ifelse(signbit(field[i]), average[i], field[i]), small)), field)
    end
    exchange!(mesh, field) # a ghost sees only part of its neighbours
end

# NEW SECTION: cell views and face fluxes of a solved equation

Solve.diagonal(e::Equation) = diagonal(e.eqn)
Solve.row_sum(e::Equation) = row_sum(e.eqn)
Solve.neighbour_sum(e::Equation, φ) = neighbour_sum(e.eqn, φ)
Solve.rhs(e::Equation) = rhs(e.eqn)

"""
    add_flux!(F, eqn)

Adds to the face field `F` the flux of the unknown of the solved equation `eqn` out of the owner of each face, that of all
its `Laplacian` and `Divergence` terms as the matrix balances them: the outward fluxes of a cell sum to its row of `A φ - b`,
less sources. A non-orthogonal correction is the one last assembled; what else is explicit (`LUSTDC()`, a term marked `Explicit`) is taken at the present
unknown, the same where the outer iterations have converged. Where a condition lags the boundary value, the flux
takes the change of the solve; that of a pressure equation only on patches whose condition of its `velocity` leaves the flux
free (`fixes_value`).
"""
function add_flux!(F, e::Equation)
    terms = map(unmarked, e.eqn.model.terms)
    foreach(_check_face_flux, terms)
    _add_flux!(F, e, terms)
end
# that of its diffusion alone, in `F`
diffusive_flux!(F, e::Equation) = (fill!(F.values, 0); _add_flux!(F, e, filter(t -> _kind(t) === :Laplacian, map(unmarked, e.eqn.model.terms))))
function _add_flux!(F, e, terms)
    g = (; terms, bcs=unconnected(e.bcs), e.method.fixed, previous=e.method.reference, e.clock.time, gDiff=mesh(e).face_gDiff)
    face_term!(mesh(e), F, with_solved_flux, F, g; boundary=true)
end
_check_face_flux(t) = nothing
_check_face_flux(t::Operator{<:Any,<:Any,<:Any,<:Divergence}) = isempty(requires(t.type.scheme)) || throw(ArgumentError(
    "the face flux of a $(typeof(t.type.scheme)) divergence needs the cell gradient its matrix was assembled with"))

# the flux F[f] and that of the terms `g.terms` of a solved equation; `at` holds the condition `bc` of a patch and its law
@inline with_solved_flux(face, F, g) = fold_terms(_with_solved_flux, F[face.id], g.terms, face, g.gDiff)
@inline function with_solved_flux(face::BoundaryFace, F, g)
    f = face.index
    v = with_condition(g.bcs, f) do bc, i
        here = BoundaryFace(face.faces, f, face.cell, i)
        at = (; bc, law=respond(bc, here, g.time), g.previous, lagged=isempty(g.fixed) || !_fixes_value(g.fixed, f))
        fold_terms(_with_solved_flux, F[f], g.terms, here, at)
    end
    something(v, F[f])
end
@inline _with_solved_flux(F, t, face, gDiff) = _with_face_flux(F, t, face, gDiff)
@inline _with_solved_flux(F, t::Operator{<:Any,<:Any,<:Any,<:Laplacian}, face, gDiff) = _add_flux(
    F + t.sign*(t.flux[face.id]*conductance(face, gDiff)*(t.phi[face.N] - t.phi[face.P])), scaled(t.sign, _assembled_sum(t.grad, t, face)))
@inline _with_solved_flux(F, t, face::BoundaryFace, at) = F + law_flux((t,), t.phi[face.cell], at.bc, at.law, face)
@inline function _with_solved_flux(F, t::Operator{<:Any,<:Any,<:Any,<:Laplacian}, face::BoundaryFace, at)
    F = _add_flux(F, boundary_flux(at.law, face, t.sign, t.flux[face.index], t.phi[face.cell], at.previous, at.lagged))
    _add_flux(F, scaled(t.sign, _assembled_sum(t.grad, t, at.bc, at.law, face)))
end


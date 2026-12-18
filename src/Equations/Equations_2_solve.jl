export solve!, assemble!, relax_matrix!, linsolve!, relax!, bound!
export nonorthogonal_face_correction, nonorthogonal_flux

# the config the internal assembly and boundary kernels still take
_config(e::Equation) = (; hardware=launch_config(e.unknown).hardware)

Base.:-(g::Grad) = Source(g, -1)

"""
    solve!(eqn; reference=nothing)
    solve!(eqn, source; reference=nothing)

Assembles and solves the bound equation `eqn` in this order: (pre-solve copies),
assembly, boundary conditions, reference value, non-orthogonal correction, matrix relaxation, cell
constraints, preconditioner, linear solve; then the bounds and limits of the unknown. A pressure
equation bound with `correctors = n` runs the sequence `n + 1` times; with a `Corrected()` Laplacian
each pass adds the non-orthogonal correction from its gradient, refreshed before the pass. A vector unknown is solved component by component.

`source` is an extra explicit source of this solve of a vector unknown only, added at assembly and
removed from the right-hand side after the last component: `solve!(U_eqn, -∇p)`. `reference` anchors cell 1
to that value: its diagonal is doubled and diagonal × `reference` added to its right-hand side.

Returns the `SolveStats` of the solve: a tuple with one per solved component for a vector unknown (x
and y on a 2D mesh, whose z component is not solved), those of the last pass for a pressure equation
with correctors (every pass is kept in the log).
"""
solve!(e::Equation; reference=nothing) = _solve!(e, (), reference)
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
    config = _config(e)
    _corrector_pass!(e)
    _assemble!(e, extra)
    apply_boundary_conditions!(e.eqn, e.bcs, nothing, e.clock.time, config)
    setReference!(e.seam, reference, 1, config)
    isnothing(e.correction) || nonorthogonal_face_correction(e.eqn, e.grad,
        find_term(Laplacian, e).flux, config; correction=e.correction)
    _relax_matrix!(e, e.unknown, nothing)
    cell_constraints!(e.eqn, e.bcs, _mesh(e.unknown))
    _update_preconditioner!(e)
    stats = _stats(solve_system!(e.seam, e.setup, e.unknown, nothing, config), e, t0)
    _keep!(e.state, (stats,))
    stats
end

function _solve!(e::Equation{<:AbstractVectorField}, extra, reference)
    t0 = device_time(e.unknown)
    U = e.unknown
    _stress!(e.stress, e)
    _assemble!(e, extra)
    results = _finish_components(e.seam, e, _components!(e, U, Val(_mesh_dim(e.mesh))))
    foreach(s -> _remove_source!(e, s), extra)
    seconds = device_time(U) - t0
    stats = map(r -> SolveStats(r..., seconds), results)
    _keep!(e.state, stats)
    stats
end

function _component!(e, φ, dir, first)
    config = _config(e)
    update_equation!(e.eqn, config)
    apply_boundary_conditions!(e.eqn, e.bcs, dir, e.clock.time, config)
    _relax_matrix!(e, φ, dir)
    first && _update_preconditioner!(e)
    _component_solve!(e.seam, e, φ, dir)
end

# the z component of a 2D mesh is not solved and has no statistics
_components!(e, U, ::Val{2}) = (_component!(e, U.x, XDir(), true), _component!(e, U.y, YDir(), false))
_components!(e, U, ::Val{3}) = (_components!(e, U, Val(2))..., _component!(e, U.z, ZDir(), false))

# (initial, final residual, iterations, converged) of each component; distributed seams (extended in
# Distribute) return local residual sums, reduced with one all-reduce for all components
_component_solve!(seam, e, φ, dir) = solve_system!(seam, e.setup, φ, dir, _config(e))
_finish_components(seam, e, results) = results

_update_preconditioner!(e::Equation) = _update_preconditioner!(e.seam, e)
_update_preconditioner!(eqn::ModelEquation, e) = update_preconditioner!(eqn.preconditioner, e.mesh, _config(e))
_update_preconditioner!(seam, e) = nothing # the distributed solver preconditions itself

"""
    assemble!(eqn)

Assembles the terms and sources of the bound equation `eqn` into its matrix and right-hand side
(boundary conditions not included), after computing the gradients the equation bound for its terms.
"""
assemble!(e::Equation) = _assemble!(e, ())
function _assemble!(e, extra)
    foreach(grad!, e.gradients)
    cell_sources!(e.eqn.model.sources, e.bcs, _mesh(e.unknown))
    discretise!(e.eqn, e.old, _config(e); rho_prev=e.rho_old, e.clock, extra)
end

"""
    relax_matrix!(eqn)

Applies the matrix relaxation of `eqn` (`DiagonalDominance()` or `Implicit()`) to its assembled
scalar matrix; `Explicit()` equations and those bound with `relaxation=nothing` are not changed.
"""
relax_matrix!(e::Equation{<:AbstractScalarField}) = _relax_matrix!(e, e.unknown, nothing)

_relax_matrix!(e, φ, dir) = _relax_matrix!(e.relaxation, e, φ, dir)
_relax_matrix!(::DiagonalDominance, e, φ, dir) =
    implicit_relaxation_diagdom!(e.eqn, φ.values, e.setup.relax, dir, _config(e))
_relax_matrix!(::Implicit, e, φ, dir) = implicit_relaxation!(e.eqn, φ.values, e.setup.relax, dir, _config(e))
_relax_matrix!(::Union{Explicit,Nothing}, e, φ, dir) = nothing

"""
    linsolve!(eqn)

Solves the assembled scalar equation `eqn` with its solver settings and returns its `SolveStats`.
"""
function linsolve!(e::Equation{<:AbstractScalarField})
    t0 = device_time(e.unknown)
    _update_preconditioner!(e)
    _stats(solve_system!(e.seam, e.setup, e.unknown, nothing, _config(e)), e, t0)
end

"""
    relax!(eqn; final=false)

Explicit relaxation of the unknown of an `Explicit()` equation towards its copy before the last
`solve!`, `φ ← φ₀ + α(φ - φ₀)`, `α` being `relax` of its solver settings, or the equation's
`final_relax` (default 1) for the final corrector of a step (`final=true`); ghost cells are
exchanged. With `α = 1` the solution is kept as it is.
"""
function relax!(e::Equation; final=false)
    e.relaxation isa Explicit || throw(ArgumentError(
        "relax!($(e.name)): only an equation bound with relaxation=Explicit() is relaxed explicitly; " *
        "$(nameof(typeof(e.relaxation)))() relaxes its matrix inside solve!"))
    e.state.relaxable || throw(ArgumentError(
        "relax!($(e.name)): no solve! since the last relax! (or none yet); the pre-solve copy is stale"))
    α = final ? oftype(e.setup.relax, e.final_relax) : e.setup.relax
    isone(α) || relax!(e.unknown, e.presolve, α)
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

_stress!(::Nothing, e) = nothing
# once per step (spec 6.1): later outer passes reuse the explicit part
function _stress!(s::StressPart, e)
    s.explicit && first_pass(e.clock) || return nothing
    transpose_stress!(s.work, s.mu, s.grad, s.bcs, e.clock.time, _config(e); cell_mueff=s.cell)
end

_apply_bounds!(::Nothing, e) = nothing
_apply_bounds!(::NeighbourAverage, e) = bound!(e.unknown, e.eqn.equation.Fx, _config(e))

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
    bound!(field, work, mesh, config)

Replaces negative values of `field` by the average of the positive values of their neighbours
(read from a copy in `work`), then exchanges ghost cells.
"""
bound!(field, config) = bound!(field, similar(field.values), config)

function bound!(field, work, config)
    (; values, mesh) = field
    (; cells, cell_neighbours) = mesh
    # Jacobi update: every cell reads its neighbours from the unbounded copy in `work`,
    # so the result does not depend on the order in which cells are bounded.
    copyto!(work, values)
    launch!(_bound!, length(values), values, work, cells, cell_neighbours)
    # a ghost cell sees only part of its neighbours, so it takes its owner's bounded value
    exchange!(field)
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

# NEW SECTION: non-orthogonal correction

# floor on the projection of dPN onto the face normal: past it the correction is clamped,
# trading the exact face gradient for a bounded explicit source
const MIN_PROJECTED_DELTA_RATIO = 0.05

# explicit non-orthogonal part of the Laplacian flux of an interior face: coefficient·A·(∇φ)_f⋅(n - e/(n⋅e))
@inline function nonorthogonal_flux(face, cells, grad, coefficient)
    (; ownerCells, area, normal, weight) = face
    cID1, cID2 = ownerCells
    gradi = weight*grad[cID1] + (one(weight) - weight)*grad[cID2]
    dPN = cells[cID2].centre - cells[cID1].centre
    projected_delta = max(dPN⋅normal, oftype(area, MIN_PROJECTED_DELTA_RATIO)*norm(dPN))
    coefficient*area*(gradi⋅(normal - dPN/projected_delta))
end

@inline store_face_correction!(::Nothing, fID, value) = nothing

@inline function store_face_correction!(correction, fID, value)
    @inbounds correction[fID] = value
    nothing
end

function nonorthogonal_face_correction(eqn, grad, flux, config; correction=nothing)
    mesh = grad.mesh
    (; faces, cells, cell_faces, cell_nsign) = mesh

    (; b) = eqn.equation

    # each cell sums the corrections of its internal faces (no atomics): the sum is the same
    # whatever the thread count, and each face's correction is evaluated alike from both cells
    launch!(_nonorthogonal_face_correction, length(cells),
        b, correction, grad, flux, faces, cells, cell_faces, cell_nsign)
end

@kernel function _nonorthogonal_face_correction(
    b, correction, grad, flux, faces, cells, cell_faces, cell_nsign)
    i = @index(Global)
    @inbounds begin
        source = zero(eltype(b))
        for fi ∈ cells.faces_range[i]
            fID = cell_faces[fi]
            face = faces[fID]
            face_correction = nonorthogonal_flux(face, cells, grad, flux[fID])

            if face.ownerCells[1] == i
                store_face_correction!(correction, fID, face_correction)
                source += face_correction
            else
                source -= face_correction
            end
        end
        b[i] += source
    end
end

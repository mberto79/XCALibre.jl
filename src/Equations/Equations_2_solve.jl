export solve!, assemble!, relax_matrix!, linsolve!, relax!, boundary_reference, bound!
export nonorthogonal_face_correction, nonorthogonal_solves

# the config the internal assembly and boundary kernels still take
_config(e::Equation) = (; hardware=launch_config(e.unknown).hardware, runtime=e.runtime)

Base.:-(g::Grad) = Source(g, -1)

"""
    solve!(eqn; reference=nothing)
    solve!(eqn, source; reference=nothing)

Assembles and solves the bound equation `eqn` in this order: (pre-solve copy for `Explicit()`),
assembly, boundary conditions, reference value, non-orthogonal correction, matrix relaxation, cell
constraints, preconditioner, linear solve; then the bounds and limits of the unknown. A pressure
equation bound with `correctors = n` runs the sequence `n + 1` times, refreshing its gradient before
each pass. A vector unknown is solved component by component.

`source` is an extra explicit source of this solve only, added at assembly and removed from the
right-hand side afterwards: `solve!(U_eqn, -∇p)`. `reference` fixes the value of cell 1.

Returns the `SolveStats` of the solve (a tuple of three for a vector unknown).
"""
solve!(e::Equation; reference=nothing) = _solve!(e, (), reference)
solve!(e::Equation, source::AbstractSourceTerm; reference=nothing) = _solve!(e, (source,), reference)

function _solve!(e::Equation{<:AbstractScalarField}, extra, reference)
    t0 = time_ns()
    config = _config(e)
    phi = e.unknown
    _save_presolve!(e)
    res = zero(_float(e.state))
    for pass ∈ 0:e.correctors
        e.correctors > 0 && _corrector_pass!(e)
        _assemble!(e, extra)
        apply_boundary_conditions!(e.eqn, e.bcs, nothing, e.clock.time, config)
        setReference!(e.seam, reference, 1, config)
        e.correctors > 0 && nonorthogonal_face_correction(e.eqn, e.grad,
            _laplacian_flux(e.eqn.model.terms...), config; correction=e.correction)
        _relax_matrix!(e, phi, nothing)
        isnothing(e.constraint) || e.constraint(e.eqn)
        _update_preconditioner!(e)
        res = solve_system!(e.seam, e.setup, phi, nothing, config)
    end
    _apply_bounds!(e.bounds, e)
    _limit!(e.limit, phi)
    e.state.relaxable = e.relaxation isa Explicit
    stats = _stats(e, res, t0)
    _keep!(e.state, (stats,))
    stats
end

function _solve!(e::Equation{<:AbstractVectorField}, extra, reference)
    t0 = time_ns()
    U = e.unknown
    _stress!(e.stress, e)
    _assemble!(e, extra)
    is3d = _is3d(e.mesh)
    rx = _component!(e, U.x, XDir(), 1)
    ry = _component!(e, U.y, YDir(), 2)
    rz = is3d ? _component!(e, U.z, ZDir(), 3) : zero(_float(e.state))
    rx, ry, rz = _finish_components(e.seam, e, (rx, ry, rz), is3d)
    foreach(s -> _remove_source!(e, s), extra)
    stats = (_stats(e, rx, t0), _stats(e, ry, t0), _stats(e, rz, t0))
    _keep!(e.state, stats)
    stats
end

function _component!(e, φ, dir, k)
    config = _config(e)
    update_equation!(e.eqn, config)
    apply_boundary_conditions!(e.eqn, e.bcs, dir, e.clock.time, config)
    _relax_matrix!(e, φ, dir)
    k == 1 && _update_preconditioner!(e)
    _component_solve!(e.seam, e, φ, dir, k)
end

# distributed seams (extended in Distribute): one exchange and one reduction for all components
_component_solve!(seam, e, φ, dir, k) = solve_system!(seam, e.setup, φ, dir, _config(e))
_finish_components(seam, e, res, is3d) = res

_float(::EquationState{N,F}) where {N,F} = F

_is3d(::Mesh2) = false
_is3d(::Mesh3) = true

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
    discretise!(e.eqn, e.old, _config(e); rho_prev=e.rho_old, time=e.clock.time, extra)
end

"""
    relax_matrix!(eqn)

Applies the matrix relaxation of `eqn` (`DiagonalDominance()` or `Implicit()`) to its assembled
scalar matrix; `Explicit()` equations are not changed.
"""
relax_matrix!(e::Equation{<:AbstractScalarField}) = _relax_matrix!(e, e.unknown, nothing)

_relax_matrix!(e, φ, dir) = _relax_matrix!(e.relaxation, e, φ, dir)
_relax_matrix!(::DiagonalDominance, e, φ, dir) =
    implicit_relaxation_diagdom!(e.eqn, φ.values, e.setup.relax, dir, _config(e))
_relax_matrix!(::Implicit, e, φ, dir) = implicit_relaxation!(e.eqn, φ.values, e.setup.relax, dir, _config(e))
_relax_matrix!(::Explicit, e, φ, dir) = nothing

"""
    linsolve!(eqn)

Solves the assembled scalar equation `eqn` with its solver settings and returns the scaled
residual before the solve.
"""
function linsolve!(e::Equation{<:AbstractScalarField})
    _update_preconditioner!(e)
    solve_system!(e.seam, e.setup, e.unknown, nothing, _config(e))
end

"""
    relax!(eqn; factor=relax)

Explicit relaxation of the unknown of an `Explicit()` equation towards its copy before the last
`solve!`, `φ ← φ₀ + α(φ - φ₀)`, `α` being `factor` (default: `relax` of its solver settings); ghost
cells are exchanged.
"""
function relax!(e::Equation; factor=e.setup.relax)
    e.relaxation isa Explicit || throw(ArgumentError(
        "relax!($(e.name)): only an equation bound with relaxation=Explicit() is relaxed explicitly; " *
        "$(nameof(typeof(e.relaxation)))() relaxes its matrix inside solve!"))
    e.state.relaxable || throw(ArgumentError(
        "relax!($(e.name)): no solve! since the last relax! (or none yet); the pre-solve copy is stale"))
    relax!(e.unknown, e.presolve, factor)
    e.state.relaxable = false
    nothing
end

"""
    boundary_reference(eqn)

Values of the unknown of an `Explicit()` equation before its last solve pass, read by the face-flux
correction at pressure-adjustable boundaries.
"""
boundary_reference(e::Equation) = e.reference

function _save_presolve!(e::Equation)
    e.relaxation isa Explicit || return nothing
    x, ref, pv = e.presolve, e.reference, e.unknown.values
    @. x = pv
    x === ref || (@. ref = pv)
    nothing
end

function _corrector_pass!(e::Equation)
    grad!(e.grad)
    isnothing(e.reference) || (@. e.reference = e.unknown.values)
    nothing
end

_stress!(::Nothing, e) = nothing
# once per step: later outer passes reuse the explicit part
function _stress!(s::StressPart, e)
    s.explicit && e.clock.pass == 1 || return nothing
    transpose_stress!(s.work, s.mu, s.grad, s.bcs, e.clock.time, _config(e); cell_mueff=s.cell)
end

_laplacian_flux(t::Operator{<:Any,<:Any,<:Any,<:Laplacian}, rest...) = t.flux
_laplacian_flux(t, rest...) = _laplacian_flux(rest...)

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
_stats(e::Equation, res, t0) = SolveStats(res, oftype(res, NaN), _linsolve_info(e.eqn.solver)..., (time_ns() - t0)/1e9)
_linsolve_info(ws::Krylov.KrylovWorkspace) = (Krylov.iteration_count(ws), _krylov_converged(ws))
_linsolve_info(ws) = (-1, true)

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

# Number of corrected pressure solves for `ncorrectors` non-orthogonal correctors: none when the
# correction is off, otherwise ncorrectors + 1, each with the explicit non-orthogonal source.
nonorthogonal_solves(ncorrectors) = ncorrectors > 0 ? ncorrectors + 1 : 0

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
            (; ownerCells, area, normal, weight) = face
            cID1 = ownerCells[1]
            cID2 = ownerCells[2]

            gradi = weight*grad[cID1] + (one(weight) - weight)*grad[cID2]
            dPN = cells[cID2].centre - cells[cID1].centre
            projected_delta = max(
                dPN⋅normal, oftype(area, MIN_PROJECTED_DELTA_RATIO)*norm(dPN))
            correction_vector = normal - dPN/projected_delta
            face_correction = flux[fID]*area*(gradi⋅correction_vector)

            if cID1 == i
                store_face_correction!(correction, fID, face_correction)
                source += face_correction
            else
                source -= face_correction
            end
        end
        b[i] += source
    end
end

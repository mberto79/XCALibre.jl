# NEW SECTION: the implicit step of a state

# the storage of a linearised state: the matrix ∂R/∂W, its solver's vectors (the unknowns of a cell side by side), and R
struct StateSystem{A,V,P,S,R,F} <: AbstractEquation
    matrix::A
    b::V
    δ::V
    pattern::P
    scratch::S
    residual::R
    fluxes::F
end
sparsity(s::StateSystem) = s.pattern
residual_scratch(s::StateSystem) = s.scratch

function _system(::Nothing, bound, W::StateField, mesh, bcs, region; name, solver, petsc_options, kw...)
    all(t -> _is_time(t) || has_jacobian(t.type), bound.terms) || throw(ArgumentError(
        "equation $name: an implicit state needs the `state_jacobian` of each of its fluxes; or advance it with an explicit `integrator`"))
    any(_is_time, bound.terms) || throw(ArgumentError("equation $name: an implicit state needs a `Time` term"))
    pattern, scratch = _system_parts(region, mesh)
    A = BlockMatrix{length(parts(W))}(pattern)
    system = StateSystem(A, block_vector(A), block_vector(A), pattern, scratch, cell_work(region, W), face_work(region, W, mesh))
    ModelEquation(nothing, bound, system, (), ()), block_solver(mesh, A, solver; petsc_options, label=String(name))
end

# each quantity keeps old levels and a rate of its own
_quantity_terms(t, W) = map(φ -> Operator(t.flux, φ, t.sign, t.type), W.fields)
function _old_levels(term::Operator{<:Any,<:StateField}, region, name, old, rho_old)
    isnothing(old) && isnothing(rho_old) && !isnothing(region) || throw(ArgumentError(
        "equation $name: an implicit state keeps its old levels in the driver of a region: bind it with `region=` and no `old`"))
    terms = _quantity_terms(term, term.phi)
    levels = map((k, t) -> _old_levels(t, region, Symbol(name, :_, k), nothing, nothing), keys(terms), values(terms))
    map(first, levels), map(last, levels)
end

# one Newton step of V ∂W/∂t + R(W) = 0: (V a₀/Δt + ∂R/∂W) δW = -(V ∂W/∂t + R), W ← W + relax δW, ∂R/∂W that of the fluxes'
# `state_jacobian`; the statistics hold the root mean square of the right-hand side
function _solve!(e::Equation{<:StateField}, extra, reference)
    (; matrix, b, δ, residual, fluxes) = e.eqn.equation
    t0, W, m, step, stats = device_time(e.unknown), e.unknown, e.mesh, StepData(e.clock), e.stats
    N = length(parts(W))
    residual!(residual, e; buffer=fluxes)
    foreach((R, t, old, ρ_old) -> _add_cells!(R, t.phi, (t,), (), m.cells, step, old, ρ_old),
        values(residual.fields), values(_quantity_terms(e.time_term, W)), e.old, e.rho_old)
    norms = rms(solved_groups(residual, length(stats)), m)
    iterations, converged = 0, true
    if all(isfinite, norms) # else the driver stops the run
        _linearise!(matrix, e.eqn.model.terms, e.eqn.equation.pattern, e.bcs, m, step)
        foreach(((k, R),) -> set_component!(b, R, k, N), enumerate(arrays(residual)))
        b .*= -1
        fill!(δ, 0)
        residual_sums!(e.seam, matrix, b, δ)
        iterations, converged = solve_block!(e.seam, matrix, b, δ, e.setup)
        foreach(((k, R),) -> get_component!(R, δ, k, N), enumerate(arrays(residual)))
        α, limit = value_type(m)(e.setup.relax), e.limit
        foreach_cell(i -> @inbounds(W[i] = _limited(limit, map((w, d) -> w + α*d, W[i], residual[i]))), W)
        exchange!(m, W)
    end
    seconds = device_time(W) - t0
    _keep!(e.state, map(r -> SolveStats(r, oftype(r, NaN), iterations, converged, seconds), norms))
    e.stats
end

# ∂R/∂W + V a₀/Δt from the Jacobians of the fluxes through the faces of each cell, then of its boundary faces
function _linearise!(A::BlockMatrix, terms, (; diag_nz, face_nz), bcs, mesh, step)
    (; nzval, rowptr, colval) = A
    (; cells, faces, cell_faces, cell_nsign, connections, boundary_cellsID, boundary_cells, boundary_cell_faces_range,
        boundary_cell_faces) = mesh
    fluxes, scheme = filter(!_is_time, terms), ddt_scheme(find_term(Time, terms).type)
    Discretise.fill_nzval!(nzval)
    foreach_cell(diag_nz) do i
        @inbounds begin
            a = ddt_diagonal(scheme, one(step.dt), cells.volume[i], step)
            D = a*one(eltype(nzval))
            for k ∈ cells.faces_range[i]
                JP, JN = sum_jacobians(fluxes, eltype(nzval), OrientedFace(faces, cells, cell_faces[k], cell_nsign[k]))
                D += JP
                nzval[face_nz[k]] += JN
            end
            nzval[diag_nz[i]] += D
        end
    end
    foreach_cell(boundary_cells) do j
        @inbounds for k ∈ boundary_cell_faces_range[j]
            f = boundary_cell_faces[k]
            i = boundary_cellsID[f]
            if is_paired(connections.pair, f)
                s = pair_side(connections, faces, cells, boundary_cellsID, f)
                JP, JN = sum_jacobians(fluxes, eltype(nzval), s.face)
                nzval[diag_nz[i]] += s.owning ? JP : -JN
                nzval[spindex(rowptr, colval, i, other_cell(s))] += s.owning ? JN : -JP
            else
                J = on_patch((c, p) -> sum_jacobians(fluxes, eltype(nzval), BoundaryFace(faces, f, i, p), c, step), bcs, f)
                isnothing(J) || (nzval[diag_nz[i]] += J)
            end
        end
    end
end
# Σ over the flux terms of (∂F/∂W_P, ∂F/∂W_N) at a face between two cells, and of ∂F/∂W_P at a boundary face
@inline sum_jacobians(terms, M, face) = foldl((J, t) -> map((a, b) -> a + t.sign*b, J, state_jacobian(t.type, t.flux, t.grad, face)),
    terms; init=(zero(M), zero(M)))
@inline function sum_jacobians(terms, M, face, c, step)
    laws = patch_laws(c, face, step)
    foldl((J, t) -> J + t.sign*state_jacobian(t.type, t.flux, t.grad, face, c, laws), terms; init=zero(M))
end

function _pattern_matches(hierarchy::AMGHierarchy, A)
    hierarchy.nrows == _m(A) || return false
    hierarchy.nnz == length(_nzval(A)) || return false
    rp = _rowptr(A)
    cv = _colval(A)
    rp === hierarchy.rowptr_ref[] && cv === hierarchy.colval_ref[] && return true
    rowptr = _cpu_vector(rp)
    colval = _cpu_vector(cv)
    length(rowptr) == length(hierarchy.rowptr_pattern) || return false
    length(colval) == length(hierarchy.colval_pattern) || return false
    h = hash(colval, hash(rowptr))
    if h == hierarchy.pattern_hash
        hierarchy.rowptr_ref[] = rp
        hierarchy.colval_ref[] = cv
        return true
    end
    @inbounds for i in eachindex(rowptr)
        Int(rowptr[i]) == hierarchy.rowptr_pattern[i] || return false
    end
    @inbounds for i in eachindex(colval)
        Int(colval[i]) == hierarchy.colval_pattern[i] || return false
    end
    hierarchy.rowptr_ref[] = rp
    hierarchy.colval_ref[] = cv
    hierarchy.pattern_hash = h
    return true
end

function _sync_finest_matrix!(hierarchy::AMGHierarchy, A)
    _copy_amg!(hierarchy, _nzval(hierarchy.host_levels[1].A), _nzval(A))
    return hierarchy
end

function _refresh_finest_level_device!(hierarchy::AMGHierarchy, A)
    backend = hierarchy.backend
    dev = hierarchy.levels[1]
    _device_copyto!(backend, _nzval(dev.A), _nzval(A))
    _refresh_diag!(dev)
    return hierarchy
end

# `mesh` gives Pairwise() its face-normal pairing bias; without it equal couplings pair in cell order
# `renew=false`: only the finest level takes the matrix
function update!(workspace::AMGWorkspace, A, solver::AMG, mesh=nothing; renew=true)
    hierarchy = workspace.hierarchy
    hierarchy.backend = get_backend(_nzval(A))
    return _amg_update!(hierarchy, workspace, _shaped!(workspace, A, something(solver.native.near_null, 0)), solver, mesh; renew)
end
_renews_coarse(workspace, solver, renew) = renew && (workspace.refresh_count + 1) % solver.refresh == 0

# A⋅diag(w), its columns scaled by the solution w > 0 of Aw = 0 after some damped sweeps from 1. A correction takes the shape of the present w also from
# coarse levels made with an earlier one, which converges better than an old w. The residual is work space here: a solve makes it after the update
function _shaped!(workspace, A, sweeps)
    iszero(sweeps) && return A
    n, a, colval = _m(A), _nzval(A), _colval(A)
    length(workspace.near_null) == n || (workspace.near_null = similar(workspace.residual))
    length(workspace.shaped) == length(a) || (workspace.shaped = similar(workspace.residual, length(a)))
    (; near_null, shaped) = workspace
    w, next = near_null, workspace.residual
    fill!(w, one(eltype(w)))
    for _ ∈ 1:sweeps
        _sweep_positive!(next, A, w)
        w, next = next, w
    end
    w === near_null || copyto!(near_null, w)
    foreach_cell(k -> @inbounds(shaped[k] = a[k]*near_null[colval[k]]), shaped)
    AMGMatrixCSR(_rowptr(A), colval, shaped, n, _n(A))
end
# w - ω D⁻¹Aw, positive whatever the signs beside the diagonal
function _sweep_positive!(next, A, w)
    rowptr, colval, a = _rowptr(A), _colval(A), _nzval(A)
    ω = eltype(a)(2/3)
    foreach_cell(next) do i
        aw, d = zero(ω), zero(ω)
        @inbounds for k ∈ rowptr[i]:rowptr[i+1]-1
            aw += a[k]*w[colval[k]]
            d += ifelse(colval[k] == i, a[k], zero(ω))
        end
        @inbounds begin
            t = w[i] - ω*aw/d
            next[i] = max(ifelse(isfinite(t), t, w[i]), (1 - ω)*w[i])
        end
    end
end

# z = diag(w) M r, M the cycle on A⋅diag(w)
function _precondition!(z, workspace::AMGWorkspace, hierarchy, solver, r)
    amg_apply_preconditioner!(z, hierarchy, solver, r)
    w = workspace.near_null
    isempty(w) || foreach_cell(i -> @inbounds(z[i] *= w[i]), z)
    z
end

function _amg_update!(hierarchy::AMGHierarchy, workspace::AMGWorkspace, A, solver::AMG, _mesh; renew=true)
    if isempty(hierarchy.host_levels)
        setup_backend = _amg_setup_backend(hierarchy.backend)
        setup_matrix = _amg_setup_matrix(A, setup_backend)
        workspace.hierarchy = setup_hierarchy(setup_matrix, solver, hierarchy.backend;
            log_diagnostics=true, index_type=eltype(hierarchy.rowptr_pattern))
        return workspace
    end

    if !_pattern_matches(hierarchy, A)
        setup_backend = _amg_setup_backend(hierarchy.backend)
        setup_matrix = _amg_setup_matrix(A, setup_backend)
        workspace.hierarchy = setup_hierarchy(setup_matrix, solver, hierarchy.backend;
            log_diagnostics=false, index_type=eltype(hierarchy.rowptr_pattern))
        return workspace
    end

    if !_renews_coarse(workspace, solver, renew)
        if hierarchy.backend isa CPU
            _sync_finest_matrix!(hierarchy, A)
            refresh_finest_level!(hierarchy, solver)
            _amg_mixed_precision(hierarchy) && _sync_storage_levels!(hierarchy)
        else
            _refresh_finest_level_device!(hierarchy, A)
        end
        workspace.refresh_count += renew
        return workspace
    end

    if hierarchy.backend isa CPU
        _sync_finest_matrix!(hierarchy, A)
        refresh_hierarchy!(hierarchy, solver)
        _amg_mixed_precision(hierarchy) && _sync_storage_levels!(hierarchy)
    else
        _refresh_finest_level_device!(hierarchy, A)
        _refresh_lambda!(hierarchy.levels[1])
        _refresh_coarse_operators!(hierarchy, solver)
    end
    workspace.refresh_count += 1
    return workspace
end

# as every solve, with the residual the iteration leaves
function _solve_system!(w::AMGWorkspace, mesh, eqn, setup, φ, component; fresh=true, renew=fresh)
    before = residual(eqn, component)
    iterations, converged = _solve_by!(setup.preconditioner, mesh, eqn, setup, φ, component; fresh, renew)
    x, dinv, r = φ.values, eqn.equation.Fx, w.residual
    before, iszero(iterations) && isnothing(setup.smoother) ? before : _residual_size(i -> @inbounds(r[i]), x, dinv), iterations, converged
end
const AMGSetup = SolverSetup{S1,S2,<:AMG} where {S1,S2}
_solve_path(setup::AMGSetup) = setup.preconditioner

function _solve_by!(solver::AMG, mesh, phiEqn, setup, result, component; fresh=true, renew=fresh)
    (; itmax, atol, rtol) = setup
    A = _A(phiEqn)
    b = _b(phiEqn, component)
    workspace = phiEqn.solver
    values = result.values
    fresh && update!(workspace, A, solver, mesh; renew)
    _smooth!(setup.smoother, phiEqn, values, component)

    # 1/|diag(A)| for the stopping norm ‖D⁻¹r‖, in Fx (scratch once `residual` has run)
    (; R, Fx, diag_nz) = phiEqn.equation
    _inv_abs_diagonal!(Fx, _nzval(A), diag_nz)
    _amg_solve_mode!(workspace, workspace.hierarchy, solver, setup.solver, A, b, values;
        itmax, atol, rtol, dscale=Fx, start=R)

    workspace.converged || _warn_unconverged(phiEqn, setup, component, _amg_reason(workspace, itmax),
        workspace.iterations, values)
    return workspace.iterations, workspace.converged
end

_amg_reason(workspace, itmax) = workspace.iterations ≥ itmax ?
    "maximum number of iterations exceeded" : "stagnating, non-finite or indefinite iteration"

_amg_solve_mode!(workspace, hierarchy, solver::AMG, ::Richardson, A, b, x; kw...) =
    amg_solve!(workspace, hierarchy, solver, A, b, x; kw...)
_amg_solve_mode!(workspace, hierarchy, solver::AMG, ::Bicgstab, A, b, x; kw...) =
    amg_bicgstab_solve!(workspace, hierarchy, solver, A, b, x; kw...)
_amg_solve_mode!(workspace, hierarchy, solver::AMG, ::Cg, A, b, x; kw...) =
    amg_cg_solve!(workspace, hierarchy, solver, A, b, x; kw...)

# NEW SECTION

@kernel function _amg_gather!(out, @Const(src), @Const(perm))
    k = @index(Global)
    @inbounds out[k] = src[perm[k]]
end

@kernel function _amg_scatter!(out, @Const(src), @Const(perm))
    k = @index(Global)
    @inbounds out[perm[k]] = src[k]
end

_matrix_free_omega(s::Jacobi) = s.weight
_matrix_free_omega(s) = 4 / 3

# NEW SECTION

function _build_matrix_free_workspace!(workspace::AMGWorkspace, A, solver::AMG, mesh)
    backend = get_backend(_nzval(A))
    _check_smoother_backend(backend, solver.smoother)
    setup_matrix = _amg_setup_matrix(A, _amg_setup_backend(backend))  # host CSR at finest precision T
    T = eltype(_nzval(_amg_matrix(setup_matrix)))
    TS = _effective_storage(T, _amg_storage(solver))
    coarse = solver.native.coarse
    handle = build_matrix_free_hierarchy(setup_matrix, solver.coarsening.merges, backend;
                          sweeps=solver.sweeps, smoother=solver.smoother,
                          omega_nominal=_matrix_free_omega(solver.smoother),
                          max_coarse=solver.coarsest, fused_top=solver.native.fuse,
                          coarse_max_rows=coarse isa Direct ? coarse.max_rows : 0,
                          scale_correction=scales_correction(solver.native),
                          coarse_storage=TS, mesh, coarse_direct=_mf_coarse_direct(coarse, backend))
    st = handle.st
    st.refresh_plan[] = build_refresh_plan(handle)
    st.coarse_inv[] = _mf_coarse_solver(coarse, st, st.refresh_plan[].coarsest_csr, backend)
    _amg_log_hierarchy(solver, backend, vcat([lv.n for lv in st.levels], st.coarse_n); matrix_free=true)
    workspace.hierarchy = st
    return workspace
end

function _amg_update!(hierarchy::MatrixFreeHierarchy, workspace::AMGWorkspace, A, solver::AMG, mesh; renew=true)
    if isempty(hierarchy.levels) || hierarchy.nrows != _m(A) || hierarchy.nnz != length(_nzval(A))
        return _build_matrix_free_workspace!(workspace, A, solver, mesh)
    end
    refresh_matrix_free_hierarchy!(hierarchy, hierarchy.refresh_plan[], A;
                                   omega_nominal=_matrix_free_omega(solver.smoother), coarse=_renews_coarse(workspace, solver, renew))
    workspace.refresh_count += renew
    return workspace
end

# NEW SECTION

function amg_apply_preconditioner!(z, hierarchy::MatrixFreeHierarchy, solver::AMG, r)
    n = hierarchy.nrows
    launch!(_amg_gather!, n, hierarchy.levels[1].rhs, r, hierarchy.cell_perm_device)
    x_perm = matrix_free_cycle!(hierarchy)
    launch!(_amg_scatter!, n, z, x_perm, hierarchy.cell_perm_device)
    return z
end

# the coarse levels lag the matrix by up to `refresh` solves: the next solves read them as they are
ModelFramework.checkpoint_state(w::AMGWorkspace) = (; w.refresh_count, hierarchy=ModelFramework.BinaryState(_copy(w.hierarchy)))
function ModelFramework.restore_state!(w::AMGWorkspace, data)
    w.refresh_count = data.refresh_count
    w.hierarchy = _copy(data.hierarchy[])
    nothing
end

# a deep copy sharing the coarse LU's UMFPACK objects, which a refresh replaces and never changes: copies of them would
# hold pointers that the finalizer of the originals frees
function _copy(h)
    seen = IdDict{Any,Any}()
    F = hasproperty(h, :coarse_fac) ? h.coarse_fac[] : nothing
    F isa SparseArrays.UMFPACK.UmfpackLU && (seen[F.symbolic] = F.symbolic; seen[F.numeric] = F.numeric)
    Base.deepcopy_internal(h, seen)
end

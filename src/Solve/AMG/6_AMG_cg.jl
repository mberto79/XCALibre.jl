@kernel function _amg_axpy_at!(y, alpha, x)
    i = @index(Global)
    @inbounds y[i] += alpha * x[i]
end

# Symmetry test for the `Cg()` gate, relative to the local matrix scale. HOST ONLY:
# scalar-indexes the CSR arrays, which a device array forbids.
function _is_symmetric(A; rtol=sqrt(eps(real(eltype(_nzval(A))))))
    rowptr = _rowptr(A); colval = _colval(A); nzval = _nzval(A)
    n = _m(A)
    T = real(eltype(nzval))
    dg = zeros(T, n)
    for i in 1:n
        d = spindex(rowptr, colval, i, i)
        dg[i] = d == 0 ? zero(T) : abs(nzval[d])
    end
    for i in 1:n
        for p in rowptr[i]:(rowptr[i + 1] - 1)
            j = colval[p]
            q = spindex(rowptr, colval, j, i)
            q == 0 && return false
            abs(nzval[p] - nzval[q]) <= rtol*max(dg[i], dg[j]) || return false
        end
    end
    return true
end

# Worst asymmetry in `A`, absolute and relative to the local diagonal: a bare "not
# symmetric" throw cannot separate a badly asymmetric matrix from one merely scaled so
# a fixed threshold bites, and those need opposite responses. HOST ONLY, as above.
function symmetry_report(A)
    rowptr = _rowptr(A); colval = _colval(A); nzval = _nzval(A)
    n = _m(A)
    T = real(eltype(nzval))
    dg = zeros(T, n)
    for i in 1:n
        d = spindex(rowptr, colval, i, i)
        dg[i] = d == 0 ? zero(T) : abs(nzval[d])
    end
    worst_abs = zero(T); worst_rel = zero(T); wi = 0; wj = 0; missing_pairs = 0
    for i in 1:n
        for p in rowptr[i]:(rowptr[i + 1] - 1)
            j = colval[p]
            q = spindex(rowptr, colval, j, i)
            if q == 0
                missing_pairs += 1
                continue
            end
            d = abs(nzval[p] - nzval[q])
            sc = max(dg[i], dg[j])
            r = sc > 0 ? d/sc : (d > 0 ? T(Inf) : zero(T))
            if r > worst_rel
                worst_rel = r; worst_abs = d; wi = i; wj = j
            end
        end
    end
    return (worst_abs = worst_abs, worst_rel = worst_rel, i = wi, j = wj,
            diag_i = wi == 0 ? zero(T) : dg[wi], diag_j = wj == 0 ? zero(T) : dg[wj],
            diag_max = isempty(dg) ? zero(T) : maximum(dg),
            structurally_missing = missing_pairs)
end

# the stopping rule of every solve path, so swapping Cg()<->AMG keeps tuned tolerances valid
_amg_eps(::Type{T}, atol, rtol, r0norm) where {T} = _stop_target(T(atol), T(rtol), r0norm)

# scale_correction makes M nonlinear and unequal or one-way sweeps make it non-symmetric; flexible PR+
# beta avoids the FR beta assumption
_amg_cg_flexible(solver::AMG) = scales_correction(solver.native) || solver.sweeps.pre != solver.sweeps.post ||
    solver.smoother isa Union{GaussSeidel,SOR}

# The report scalar-indexes, so it needs the HOST operator: handed the device matrix a
# GPU run throws a CUDA scalar-indexing error in place of this ArgumentError. A
# matrix-free hierarchy keeps no host copy, so it gets the short form.
_host_operator(hierarchy::AMGHierarchy) =
    isempty(hierarchy.host_levels) ? nothing : hierarchy.host_levels[1].A
_host_operator(::AbstractAMGHierarchy) = nothing

_cg_symmetry_error(::Nothing) = ArgumentError(
    "AMG with solver=Cg() requires a symmetric matrix.\n" *
    "Use solver=Bicgstab() or Richardson() for a non-symmetric operator.")

function _cg_symmetry_error(A)
    r = symmetry_report(A)
    return ArgumentError(string(
        "AMG with solver=Cg() requires a symmetric matrix.\n",
        "  worst |A[i,j]-A[j,i]| = ", r.worst_abs, "  at (", r.i, ",", r.j, ")\n",
        "  relative to local diagonal = ", r.worst_rel,
        "   (diag there ", r.diag_i, " / ", r.diag_j, ", max diag ", r.diag_max, ")\n",
        "  structurally missing transpose entries = ", r.structurally_missing, "\n\n",
        "A relative value near machine precision means the matrix IS symmetric and the\n",
        "test scale is wrong. A relative value of order 0.1-1 means it is genuinely\n",
        "non-symmetric - use solver=Bicgstab() or Richardson() instead."))
end

@inline _in_norm(::Nothing, i) = true
@inline _in_norm(dinv, i) = @inbounds dinv[i]

function amg_cg_solve!(workspace::AMGWorkspace, hierarchy::AbstractAMGHierarchy, solver::AMG, A, b, x; itmax, atol, rtol, dscale=nothing, start=nothing)
    if !hierarchy.is_symmetric
        throw(_cg_symmetry_error(_host_operator(hierarchy)))
    end
    T = eltype(x)
    (; residual, preconditioned, search, q) = workspace
    r, z, p, rows = residual, preconditioned, search, Rows(_nzval(A), _colval(A), _rowptr(A), dscale)
    flex = _amg_cg_flexible(solver)
    _start_residual!(hierarchy, r, A, x, b, start)
    _reset_residual_history!(workspace)
    rnorm = _scaled_norm(r, dscale)
    r0 = max(rnorm, floatmin(T)) # rel is relative to ‖D⁻¹r₀‖, in the stopping norm
    _push_residual_norm_history!(workspace, rnorm)
    ε = _amg_eps(T, atol, rtol, rnorm)
    rel = rnorm / r0
    initial_rel = rel
    if rnorm <= ε
        workspace.iterations = 0
        workspace.converged = true
        workspace.last_relative_residual = rel
        _update_cycle_factor!(hierarchy, initial_rel, rel, 0, solver)
        return x
    end

    amg_apply_preconditioner!(z, hierarchy, solver, r)
    rz = foreach_sum(i -> @inbounds((p[i] = z[i]; r[i]*z[i])), zero(T), r)
    # No eps(T) floor: pq/rz ~ ||r||^2, so eps floor false-trips for small ||b||
    if !isfinite(rz) || rz <= zero(T)
        workspace.iterations = 0
        workspace.converged = false
        workspace.last_relative_residual = rel
        _update_cycle_factor!(hierarchy, initial_rel, rel, 0, solver)
        return x
    end
    best_rnorm = rnorm
    stall = 0
    stall_limit = 20
    k = 0
    while k < itmax
        k += 1
        pq = foreach_sum(i -> @inbounds((q[i] = row(rows, p, i); p[i]*q[i])), zero(T), p)
        if !isfinite(pq) || pq <= zero(T)
            k -= 1
            break
        end
        α = rz / pq
        if !isfinite(α)
            k -= 1
            break
        end
        rnorm = sqrt(foreach_sum(zero(T), r) do i
            @inbounds (x[i] += α*p[i]; r[i] -= α*q[i]; abs2(_in_norm(dscale, i)*r[i]))
        end)
        _push_residual_norm_history!(workspace, rnorm)
        rel = rnorm / r0
        if !isfinite(rnorm) || !isfinite(rel)
            break
        end
        rnorm <= ε && break
        if rnorm < best_rnorm * (one(T) - T(1e-4))
            best_rnorm = rnorm
            stall = 0
        else
            stall += 1
            stall >= stall_limit && break
        end
        amg_apply_preconditioner!(z, hierarchy, solver, r)
        rz_new, qz = foreach_sum(i -> @inbounds(SVector(r[i]*z[i], q[i]*z[i])), zero(SVector{2,T}), r)
        if !isfinite(rz_new) || rz_new <= zero(T)
            break
        end
        β = flex ? max(zero(T), -α*qz/rz) : rz_new/rz # z⋅(r - r of the step before) = -α z⋅q
        if !isfinite(β)
            break
        end
        foreach_cell(i -> @inbounds(p[i] = z[i] + β*p[i]), p)
        rz = rz_new
    end
    workspace.iterations = k
    workspace.converged = rnorm <= ε
    workspace.last_relative_residual = rel
    _update_cycle_factor!(hierarchy, initial_rel, rel, k, solver)
    return x
end

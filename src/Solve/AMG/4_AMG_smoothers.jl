@kernel function _amg_fill!(x, value)
    i = @index(Global)
    @inbounds x[i] = value
end

@kernel function _amg_copy!(dest, src)
    i = @index(Global)
    @inbounds dest[i] = src[i]
end

# Residual form preserves bits near the fixed point; diagonal-excluded form injects Float32 noise
@kernel function _amg_jacobi_step!(x_new, x_old, b, rowptr, colval, nzval, invdiag, omega)
    i = @index(Global)
    T = eltype(x_new)
    sigma = zero(T)
    @inbounds begin
        for p in rowptr[i]:(rowptr[i + 1] - 1)
            sigma += nzval[p] * x_old[colval[p]]
        end
        x_new[i] = x_old[i] + omega * invdiag[i] * (b[i] - sigma)
    end
end

# the same sweep where the residual of x is known
@kernel function _amg_jacobi_correction!(x_new, x, residual, invdiag, omega)
    i = @index(Global)
    @inbounds x_new[i] = x[i] + omega * invdiag[i] * residual[i]
end

# x + s c, and the residual of it from that of x
@kernel function _amg_correct!(x, residual, s, c, Ac)
    i = @index(Global)
    @inbounds begin
        x[i] += s * c[i]
        residual[i] -= s * Ac[i]
    end
end

# Ac and the step (r⋅c)/(c⋅Ac) along c that leaves the least error
function _scaled_step!(Ac, A, c, r)
    rows, T = Rows(_nzval(A), _colval(A), _rowptr(A), nothing), eltype(Ac)
    _amg_scale_factor(foreach_sum(i -> @inbounds((Ac[i] = row(rows, c, i); SVector(r[i]*c[i], c[i]*Ac[i]))), zero(SVector{2,T}), Ac)...)
end

function _amg_axpy!(hierarchy::AbstractAMGHierarchy, x, a, y)
    launch!(_amg_axpy_at!, length(x), x, a, y)
    return x
end

function _amg_scale_factor(num::T, den::T) where {T}
    (isfinite(num) && isfinite(den) && den > zero(T)) || return one(T)
    sf = num / den
    return isfinite(sf) ? sf : one(T)
end

# 1/aᵢᵢ, one for a zero diagonal; no threshold, as the entries of a matrix may have any size
@inline _inv_diagonal(aii) = iszero(aii) ? one(aii) : inv(aii)

@kernel function _amg_extract_diagonal!(diagonal, inv_diagonal, nzval, diagonal_index)
    i = @index(Global)
    T = eltype(diagonal)
    @inbounds begin
        idx = diagonal_index[i]
        aii = idx == 0 ? one(T) : nzval[idx]
        diagonal[i] = aii
        inv_diagonal[i] = _inv_diagonal(aii)
    end
end

@kernel function _amg_scaled_rowsum!(rowsums, @Const(rowptr), @Const(nzval), @Const(invdiag))
    i = @index(Global)
    s = zero(eltype(rowsums))
    @inbounds for p in rowptr[i]:(rowptr[i + 1] - 1)
        s += abs(nzval[p])
    end
    @inbounds rowsums[i] = s * abs(invdiag[i])
end

# ‖D⁻¹A‖∞ ≥ λmax(D⁻¹A) (Gershgorin), at least 1; `rowsums` is scratch
function _lambda_bound!(rowsums, A, invdiag)
    launch!(_amg_scaled_rowsum!, _m(A), rowsums, _rowptr(A), _nzval(A), invdiag)
    return _lambda_bound(rowsums)
end
_lambda_bound(rowsums) = max(maximum(rowsums), one(eltype(rowsums)))

@kernel function _amg_chebyshev_first_step!(x, direction, residual, invdiag, alpha)
    i = @index(Global)
    @inbounds begin
        direction[i] = invdiag[i] * residual[i]
        x[i] += alpha * direction[i]
    end
end

@kernel function _amg_chebyshev_step!(x, direction, residual, invdiag, alpha, beta)
    i = @index(Global)
    @inbounds begin
        direction[i] = invdiag[i] * residual[i] + beta * direction[i]
        x[i] += alpha * direction[i]
    end
end

function _fill_amg!(hierarchy::AbstractAMGHierarchy, x, value)
    launch!(_amg_fill!, length(x), x, value)
    return x
end

function _copy_amg!(hierarchy::AbstractAMGHierarchy, dest, src)
    launch!(_amg_copy!, length(dest), dest, src)
    return dest
end

function _residual!(hierarchy::AMGHierarchy, r, A::AMGMatrixCSR, x, b)
    launch!(_amg_csr_residual!, _m(A), r, _rowptr(A), _colval(A), _nzval(A), x, b)
    return r
end

function _level_jacobi_omega(smoother::Jacobi, level::AMGLevel)
    T = eltype(level.x)
    lambda_max = max(T(level.lambda_max), one(T))
    # weight is lambda_max-scaled; clamp below 2/lambda_max for SPD stability
    return min(T(smoother.weight), T(2) - eps(T)) / lambda_max
end

# `residual`: that of level.x where it is known (`b` of a level.x that is zero), which spares the first sweep a product
function _apply_level_smoother!(hierarchy::AMGHierarchy, smoother, level::AMGLevel, b, loops, residual=nothing)
    loops > 0 || return level.x
    _check_smoother_backend(hierarchy.backend, smoother)
    return _apply_level_smoother_impl!(hierarchy, smoother, level, b, loops, residual)
end

function _apply_level_smoother_impl!(hierarchy::AMGHierarchy, smoother::Jacobi, level::AMGLevel, b, loops, residual=nothing)
    isnothing(residual) || launch!(_amg_jacobi_correction!, length(level.x), level.x, level.x, residual, level.inv_diagonal, _level_jacobi_omega(smoother, level))
    return _amg_jacobi!(hierarchy, smoother, level, level.A, b, loops - !isnothing(residual))
end

function _amg_jacobi!(hierarchy::AMGHierarchy, smoother::Jacobi, level::AMGLevel, A::AMGMatrixCSR, b, loops)
    omega = _level_jacobi_omega(smoother, level)
    for _ in 1:loops
        launch!(_amg_jacobi_step!,
            length(level.x),
            level.tmp,
            level.x,
            b,
            _rowptr(A),
            _colval(A),
            _nzval(A),
            level.inv_diagonal,
            omega
        )
        level.x, level.tmp = level.tmp, level.x
    end
    return level.x
end

function _chebyshev_bounds(smoother::Chebyshev, level::AMGLevel)
    T = eltype(level.x)
    lambda_max = max(T(smoother.lambda_scale) * T(level.lambda_max), one(T))
    lambda_min = lambda_max / T(smoother.eig_ratio)
    center = (lambda_max + lambda_min) / T(2)
    radius = (lambda_max - lambda_min) / T(2)
    return center, radius
end

# α and β of step k = 2, 3, ... from the α before: β₂ = (δα₁)²/2, βₖ = (δαₖ₋₁)²/4 (Saad, Iterative Methods, alg. 12.1)
@inline function _chebyshev_coefficients(alpha, center, radius, k)
    beta = (radius*alpha)^2/(k == 2 ? 2 : 4)
    return inv(center - beta/alpha), beta
end

function _apply_level_smoother_impl!(hierarchy::AMGHierarchy, smoother::Chebyshev, level::AMGLevel, b, loops, residual=nothing)
    for k in 1:loops
        center, radius = _chebyshev_bounds(smoother, level)
        alpha = inv(center)
        r = k == 1 && !isnothing(residual) ? residual : _residual!(hierarchy, level.tmp, level.A, level.x, b)
        launch!(_amg_chebyshev_first_step!,
            length(level.x),
            level.x,
            level.direction,
            r,
            level.inv_diagonal,
            alpha
        )
        for step in 2:smoother.degree
            alpha, beta = _chebyshev_coefficients(alpha, center, radius, step)
            _residual!(hierarchy, level.tmp, level.A, level.x, b)
            launch!(_amg_chebyshev_step!,
                length(level.x),
                level.x,
                level.direction,
                level.tmp,
                level.inv_diagonal,
                alpha,
                beta
            )
        end
    end
    return level.x
end

function _amg_forward_sweep!(x, A::AMGMatrixCSR, b, diagonal, omega)
    rowptr = _rowptr(A)
    colval = _colval(A)
    nzval = _nzval(A)
    T = eltype(x)
    @inbounds for i in 1:_m(A)
        sigma = zero(T)
        aii = diagonal[i]
        for p in rowptr[i]:(rowptr[i + 1] - 1)
            j = colval[p]
            j == i && continue
            sigma += nzval[p] * x[j]
        end
        if !iszero(aii)
            gs_value = (b[i] - sigma) / aii
            x[i] = (one(T) - omega) * x[i] + omega * gs_value
        end
    end
    return x
end

function _amg_backward_sweep!(x, A::AMGMatrixCSR, b, diagonal, omega)
    rowptr = _rowptr(A)
    colval = _colval(A)
    nzval = _nzval(A)
    T = eltype(x)
    @inbounds for i in _m(A):-1:1
        sigma = zero(T)
        aii = diagonal[i]
        for p in rowptr[i]:(rowptr[i + 1] - 1)
            j = colval[p]
            j == i && continue
            sigma += nzval[p] * x[j]
        end
        if !iszero(aii)
            gs_value = (b[i] - sigma) / aii
            x[i] = (one(T) - omega) * x[i] + omega * gs_value
        end
    end
    return x
end

_apply_sweep!(::_Forward, x, A::AMGMatrixCSR, b, diagonal, omega) = _amg_forward_sweep!(x, A, b, diagonal, omega)

function _apply_sweep!(::_Symmetric, x, A::AMGMatrixCSR, b, diagonal, omega)
    _amg_forward_sweep!(x, A, b, diagonal, omega)
    _amg_backward_sweep!(x, A, b, diagonal, omega)
    return x
end

function _apply_level_smoother_impl!(hierarchy::AMGHierarchy, smoother::SweepSmoother, level::AMGLevel, b, loops, residual=nothing)
    order, omega = _sweep_order(smoother), eltype(level.x)(_sweep_omega(smoother))
    for _ in 1:loops
        _apply_sweep!(order, level.x, level.A, b, level.diagonal, omega)
    end
    return level.x
end

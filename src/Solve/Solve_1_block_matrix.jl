export BlockMatrix, block_vector, set_block!, set_component!, add_component!, get_component!
export BlockSystem, solve_block!, solve_from_zero!, residual_sums!, scaled_residuals

# NEW SECTION: matrices of N×N blocks

# one N×N block per entry of a cell pattern, the coefficients between the N unknowns of two cells; its vectors hold the
# unknowns of a cell side by side
struct BlockMatrix{N,F,V<:AbstractVector,VI<:AbstractVector}
    nzval::V
    rowptr::VI
    colval::VI
    diag_nz::VI
end
function BlockMatrix{N}(s::Sparsity) where N
    v = _nzval(s.A)
    nzval = zeros_like(v, length(v), SMatrix{N,N,eltype(v),N*N})
    BlockMatrix{N,eltype(v),typeof(nzval),typeof(s.diag_nz)}(nzval, _rowptr(s.A), _colval(s.A), s.diag_nz)
end
Base.eltype(::BlockMatrix{N,F}) where {N,F} = F
Base.size(A::BlockMatrix{N}) where N = (n = N*length(A.diag_nz); (n, n))
Base.size(A::BlockMatrix, d) = size(A)[d]

block_vector(A::BlockMatrix{N,F}) where {N,F} = zeros_like(A.nzval, size(A, 1), F)
_blocks(::Val{N}, x) where N = (v = _data(x); reinterpret(SVector{N,eltype(v)}, v))

# the scalar entries `nzval` of the same pattern as the coefficients of unknown `col` in the equation of unknown `row`
function set_block!(A::BlockMatrix{N}, nzval, row, col) where N
    B, at = A.nzval, row + (col - 1)*N
    foreach_cell(k -> @inbounds(B[k] = Base.setindex(B[k], nzval[k], at)), B)
end

# the values `v` of unknown `k` of `N` in the interlaced vector `x`, and back
set_component!(x, v, k, N) = foreach_cell(i -> @inbounds(x[(i - 1)*N + k] = v[i]), v)
add_component!(x, v, k, N) = foreach_cell(i -> @inbounds(x[(i - 1)*N + k] += v[i]), v)
get_component!(v, x, k, N) = foreach_cell(i -> @inbounds(v[i] = x[(i - 1)*N + k]), v)

# (A x)_i of a row of blocks
Base.@propagate_inbounds function _block_row(nzval, rowptr, colval, x, i)
    s = zero(eltype(x))
    for k ∈ rowptr[i]:(rowptr[i + 1] - 1)
        s += nzval[k]*x[colval[k]]
    end
    s
end

function LinearAlgebra.mul!(y, A::BlockMatrix{N}, x) where N
    (; nzval, rowptr, colval) = A
    yb, xb = _blocks(Val(N), y), _blocks(Val(N), x)
    foreach_cell(i -> @inbounds(yb[i] = _block_row(nzval, rowptr, colval, xb, i)), yb)
    y
end

# the same matrix with one entry per coefficient, rows and columns in the order of its vectors
function expanded(B::BlockMatrix{N,F}) where {N,F}
    rowptr, colval = Array(B.rowptr), Array(B.colval)
    TI = eltype(colval)
    _check_index_capacity(TI, N^2*length(colval), "the entries of a block matrix")
    i, j = TI[], TI[]
    for c ∈ 1:length(rowptr) - 1, r ∈ 1:N, k ∈ rowptr[c]:rowptr[c + 1] - 1, q ∈ 1:N
        push!(i, (c - 1)*N + r); push!(j, (colval[k] - 1)*N + q)
    end
    ModelFramework._build_A(get_backend(B.nzval), i, j, zeros(F, length(i)), size(B, 1))
end
block_size(::BlockMatrix{N}) where N = N

# its values from the blocks: row r of cell c holds the r-th rows of the blocks of c, one after the other
function expand!(nzval, B::BlockMatrix{N}) where N
    blocks, rowptr = B.nzval, B.rowptr
    foreach_cell(B.diag_nz) do c
        @inbounds begin
            start, len = rowptr[c], rowptr[c + 1] - rowptr[c]
            for k ∈ 0:len - 1, r ∈ 1:N, q ∈ 1:N
                nzval[(start - 1)*N^2 + (r - 1)*len*N + k*N + q] = blocks[start + k][r, q]
            end
        end
    end
end

# NEW SECTION: point-block Jacobi

# the inverse of the diagonal block of each cell
struct BlockJacobi{N,V}
    inverse::V
end
function BlockJacobi(A::BlockMatrix{N}) where N
    v = zeros_like(A.nzval, length(A.diag_nz))
    BlockJacobi{N,typeof(v)}(v)
end
function update_preconditioner!(P::BlockJacobi, A::BlockMatrix)
    (; nzval, diag_nz), D = A, P.inverse
    foreach_cell(i -> @inbounds(D[i] = inv(nzval[diag_nz[i]])), D)
end
function LinearAlgebra.mul!(y, P::BlockJacobi{N}, x) where N
    D, yb, xb = P.inverse, _blocks(Val(N), y), _blocks(Val(N), x)
    foreach_cell(i -> @inbounds(yb[i] = D[i]*xb[i]), yb)
    y
end

# NEW SECTION: the solve

struct BlockSolver{P,W,V}
    preconditioner::P
    workspace::W
    R::V # b - A x
    S::V # D⁻¹R
    name::String
end

# the linear solver of a block matrix on `mesh`: Krylov.jl's, or PETSc's on a distributed mesh (Distribute)
function block_solver(mesh, A::BlockMatrix, setup; label="", kwargs...)
    check_block_setup(mesh, setup)
    R = block_vector(A)
    BlockSolver(BlockJacobi(A), _workspace(setup.solver, R, eltype(A.rowptr)), R, block_vector(A), _solve_name(setup, label))
end
function check_block_setup(mesh, setup)
    refuse_derivatives(mesh, "a System or an implicit state")
    setup.preconditioner isa Jacobi && isnothing(setup.smoother) && setup.precision isa FullPrecision && !(setup.solver isa Richardson) ||
        throw(ArgumentError("a System is solved with Cg(), Cgs(), Bicgstab() or Gmres(), Jacobi() (the inverse of the cell blocks), FullPrecision() and no smoother"))
end

# (Σ|b - A x|, Σ|a_ii x_i|) of each unknown over the first `n` cells, the local part of `scaled_residuals`; R = b - A x
residual_sums!(s::BlockSolver, A, b, x) = block_residual!(s.R, A, b, x, length(A.diag_nz))
function block_residual!(R, A::BlockMatrix{N,F}, b, x, n) where {N,F}
    (; nzval, rowptr, colval, diag_nz) = A
    r, bb, xb = map(v -> _blocks(Val(N), v), (R, b, x))
    foreach_cell(i -> @inbounds(r[i] = bb[i] - _block_row(nzval, rowptr, colval, xb, i)), r)
    z = zero(SVector{N,F})
    mapreduce(v -> abs.(v), +, view(r, 1:n); init=z),
        mapreduce((d, v) -> abs.(diag(d) .* v), +, view(nzval, view(diag_nz, 1:n)), view(xb, 1:n); init=z)
end

# the residuals of each unknown from the local sums before and after a solve, in one reduction over the ranks
function scaled_residuals(mesh, before, after)
    sums = global_sum(collect(Iterators.flatten((before..., after...))), mesh)
    N = length(first(before))
    part(k) = sums[(k - 1)*N + 1:k*N]
    _scaled_residual.(part(1), part(2)), _scaled_residual.(part(3), part(4))
end

# (iterations, converged); `s.R` holds b - A x
function solve_block!(s::BlockSolver, A, b, x, setup)
    (; preconditioner, workspace, R, S) = s
    update_preconditioner!(preconditioner, A)
    mul!(S, preconditioner, R)
    r0 = _norm(S)
    isfinite(r0) || error("$(s.name): the diagonal block of a cell is singular, or a value is not finite")
    iterations, converged = _krylov!(workspace, A, R, x, S, preconditioner, nothing, setup, r0)
    if !converged
        block_residual!(R, A, b, x, length(A.diag_nz))
        mul!(S, preconditioner, R)
        _warn_unconverged(s.name, workspace.stats.status, iterations, _norm(S), "‖D⁻¹(b - Ax)‖₂", setup, (:unconverged_solve, s.name))
    end
    iterations, converged
end

# a block matrix with the vectors of its solve, and what it is solved through
struct BlockSystem{A,V,S,SS}
    matrix::A
    b::V
    x::V
    solver::S # Krylov.jl's, or PETSc's on a distributed mesh
    setup::SS
end
nonvalue(@nospecialize(T::Type{<:BlockSystem})) = true
function BlockSystem{N}(pattern::Sparsity, mesh, setup; kw...) where N
    A = BlockMatrix{N}(pattern)
    BlockSystem(A, block_vector(A), block_vector(A), block_solver(mesh, A, setup; kw...), setup)
end

# solves for `x` from its values: (iterations, converged), and the residual sums before the solve
function solve_block!(s::BlockSystem)
    before = residual_sums!(s)
    (solve_block!(s.solver, s.matrix, s.b, s.x, s.setup)..., before)
end
# solves for `x` from zero, whose residual is b: (iterations, converged)
function solve_from_zero!((; matrix, b, x, solver, setup)::BlockSystem)
    fill!(x, 0)
    copyto!(solver.R, b)
    solve_block!(solver, matrix, b, x, setup)
end
residual_sums!(s::BlockSystem) = residual_sums!(s.solver, s.matrix, s.b, s.x)

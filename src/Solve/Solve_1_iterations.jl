# NEW SECTION: conjugate gradients and BiCGStab, with all the work on a cell that one pass allows

# the rows of A x and of |D|⁻¹A x, `dinv` holding 1/|D|
struct Rows{V,C,R,D}
    nzval::V
    colval::C
    rowptr::R
    dinv::D
end
Adapt.@adapt_structure Rows
Base.@propagate_inbounds function row((; nzval, colval, rowptr)::Rows, x, i)
    s = zero(eltype(x))
    for k ∈ rowptr[i]:(rowptr[i+1] - 1)
        s += nzval[k]*x[colval[k]]
    end
    s
end
Base.@propagate_inbounds scaled_row(A::Rows, x, i) = A.dinv[i]*row(A, x, i)

# |D|⁻¹r, as it is read
struct DiagonalSolve{D,R}
    dinv::D
    r::R
end
Adapt.@adapt_structure DiagonalSolve
Base.@propagate_inbounds Base.getindex(z::DiagonalSolve, i) = z.dinv[i]*z.r[i]

# The vectors of an iteration, of numbers or of one static vector per cell, and `dinv`, 1/|D|. Every component of a vector has step lengths and
# a stopping test of its own: they advance as if each were solved alone, for one pass over the matrix. On a distributed `mesh` the
# rows are the owned ones, the sums those of all ranks, and a vector takes its ghosts before a product.
struct Iteration{S<:AbstractLinearSolver,E,V<:NamedTuple,M}
    solver::S
    vectors::V
    mesh::M
    Iteration(solver::S, vectors::V, mesh::M) where {S,V,M} = new{S,eltype(vectors.r),V,M}(solver, vectors, mesh)
end
_mesh(x) = x.mesh
own_rows(w::Iteration) = owned(_mesh(w), w.vectors.r)
foreach_row(f::F, w) where F = foreach_cell(f, own_rows(w))
sum_rows(f::F, z, w) where F = global_sum(foreach_sum(f, z, own_rows(w)), _mesh(w))
_names(::Cg, ::Jacobi) = (:dinv, :r, :p, :q)
_names(::Bicgstab, ::Jacobi) = (:dinv, :r, :p, :v, :t, :c)
_names(s, _) = (_names(s, Jacobi())..., _directions(s)...)
_directions(::Cg) = (:z,)
_directions(::Bicgstab) = (:y, :z)
# `work(make, key)` may give vectors of equations solved one at a time to share
function Iteration(solver, preconditioner, b, ::Type{E}, mesh, work=(make, key) -> make()) where E
    names, n = _names(solver, preconditioner), length(b)
    vector(k, E) = work(() -> similar(b, E, n), (Iteration, k, typeof(b), E, n))
    Iteration(solver, NamedTuple{names}((vector(0, eltype(b)), ntuple(k -> vector(k, E), length(names) - 1)...)), mesh)
end

# solves A x = b from the present x with the preconditioner `P` (`nothing`: the diagonal, at `diag_nz` of the values of `A`): the residual before
# and after, Σ|b - Ax|/Σ|Dx|, the last from the recurrence of the iteration, the iterations, whether it converged and the last ‖D⁻¹(b - Ax)‖₂, each a
# number or one for each component
function solve_rows!(w::Iteration, A, diag_nz, x, b, P, (; atol, rtol, itmax))
    _inv_abs_diagonal!(w.vectors.dinv, _nzval(A), diag_nz)
    rows = Rows(_nzval(A), _colval(A), _rowptr(A), w.vectors.dinv)
    before, r² = start!(w, rows, x, b)
    target = _stop_target.(atol, rtol, sqrt.(r²)).^2
    active = (r² .> target) .& isfinite.(r²)
    any(active) || return before, before, zero.(r²), r² .<= target, sqrt.(r²)
    iterations, r² = advance_rows!(w.solver, w, rows, x, P, r², target, active, itmax)
    before, last_residual(w, x), iterations, r² .<= target, sqrt.(r²)
end

# the residual of x₀, scaled as the iteration takes it, with its size and that of the solution
function start!(w::Iteration, A, x, b)
    (; solver, vectors) = w
    (; r, dinv) = vectors
    e, d, r² = sum_rows(zero(SVector{3,eltype(r)}), w) do i
        @inbounds begin
            s, d⁻¹ = b[i] .- row(A, x, i), dinv[i]
            r[i] = _kept(solver, s, d⁻¹)
            SVector(abs.(s), abs.(x[i]./d⁻¹), abs2.(d⁻¹.*s))
        end
    end
    _scaled_residual.(e, d), r²
end
@inline _kept(::Cg, s, d⁻¹) = s
@inline _kept(::Bicgstab, s, d⁻¹) = d⁻¹.*s
@inline _unscaled(::Cg, r, d⁻¹) = r
@inline _unscaled(::Bicgstab, r, d⁻¹) = r./d⁻¹

function last_residual(w::Iteration, x)
    (; solver, vectors) = w
    (; r, dinv) = vectors
    _residual_size(i -> @inbounds(_unscaled(solver, r[i], dinv[i])), x, dinv, eltype(r), _mesh(w))
end
# Σ|r|/Σ|Dx| of the residual r(i)
_residual_size(r::F, x, dinv, ::Type{E}=eltype(x)) where {F,E} = _scaled_residual.(_size_sums(r, x, dinv, E, dinv)...)
_residual_size(r::F, x, dinv, ::Type{E}, mesh) where {F,E} = _scaled_residual.(global_sum(_size_sums(r, x, dinv, E, owned(mesh, dinv)), mesh)...)
_size_sums(r::F, x, dinv, ::Type{E}, rows) where {F,E} =
    foreach_sum(i -> @inbounds(SVector(abs.(r(i)), abs.(x[i]./dinv[i]))), zero(SVector{2,E}), rows)

# a/b, zero where there is none, and for a component that has finished
@inline _step(a, b, active) = (s = a/b; ifelse(active & isfinite(s), s, zero(a)))
_usable(a) = isfinite(a) & !iszero(a)
# the step a along d; none where a is zero, also of a direction that has overflowed
@inline _along(a, d) = ifelse(iszero(a), zero(d), a*d)

# z = P⁻¹r and r⋅z
_solved(::Nothing, w) = DiagonalSolve(w.dinv, w.r)
_solved(P, w) = w.z
precondition!(::Nothing, w, rz) = rz
function precondition!(P, w, rz)
    (; r, z) = w.vectors
    _apply!(z, P, r)
    sum_rows(i -> @inbounds(r[i].*z[i]), zero(eltype(r)), w)
end
function _apply!(z, P, r)
    apply! = _prec_ldiv(P) ? ldiv! : mul!
    apply!(_krylov_vector(z), _prec_op(P), _krylov_vector(r))
end

function advance_rows!(::Cg, w, A, x, P, r², target, active, itmax)
    (; r, p, q, dinv) = w.vectors
    z = _solved(P, w.vectors)
    ρ = precondition!(P, w, sum_rows(i -> @inbounds(r[i].*r[i].*dinv[i]), zero(eltype(r)), w))
    β, iterations = zero(ρ), zero.(ρ)
    for k ∈ 1:itmax
        let β = β
            foreach_row(w) do i
                @inbounds p[i] = ifelse.(iszero.(β), z[i], z[i] .+ β.*p[i])
            end
        end
        exchange!(_mesh(w), p)
        pq = sum_rows(zero(ρ), w) do i
            @inbounds (q[i] = row(A, p, i); p[i].*q[i])
        end
        α = _step.(ρ, pq, active)
        r², rz = sum_rows(zero(SVector{2,typeof(ρ)}), w) do i
            @inbounds begin
                x[i] = x[i] .+ _along.(α, p[i])
                s, d⁻¹ = r[i] .- _along.(α, q[i]), dinv[i]
                r[i] = s
                SVector(abs2.(d⁻¹.*s), s.*s.*d⁻¹)
            end
        end
        iterations = ifelse.(active, oftype.(ρ, k), iterations)
        active = active .& (r² .> target) .& _usable.(α)
        any(active) || break
        rz = precondition!(P, w, rz)
        β, ρ = _step.(rz, ρ, active), rz
    end
    iterations, r²
end

# the direction an iteration takes for d: d itself with the diagonal, whose scaling the rows have, else P⁻¹D d
_direction!(::Nothing, y, d, w) = d
function _direction!(P, y, d, (; dinv))
    foreach_cell(i -> @inbounds(y[i] = d[i]./dinv[i]), y)
    _apply!(y, P, y)
    y
end

function advance_rows!(solver::Bicgstab, w, A, x, P, r², target, active, itmax)
    (; r, p, v, t, c) = w.vectors
    ρ, iterations, restarted = _shadow!(w, r, active .| true, r²), zero.(r²), active .& false
    for k ∈ 1:itmax
        y = _direction!(P, get(w.vectors, :y, p), p, w.vectors)
        exchange!(_mesh(w), y)
        cv = sum_rows(zero(ρ), w) do i
            @inbounds (v[i] = scaled_row(A, y, i); c[i].*v[i])
        end
        α = _step.(ρ, cv, active)
        foreach_row(i -> @inbounds(r[i] = r[i] .- _along.(α, v[i])), w)
        z = _direction!(P, get(w.vectors, :z, r), r, w.vectors)
        exchange!(_mesh(w), z)
        tr, tt, ct, cr = sum_rows(zero(SVector{4,typeof(ρ)}), w) do i
            @inbounds begin
                tᵢ, rᵢ, cᵢ = scaled_row(A, z, i), r[i], c[i]
                t[i] = tᵢ
                SVector(tᵢ.*rᵢ, tᵢ.*tᵢ, cᵢ.*tᵢ, cᵢ.*rᵢ)
            end
        end
        ω = _step.(tr, tt, active)
        ρ⁺ = cr .- ω.*ct
        β = _step.(ρ⁺, ρ, active).*_step.(α, ω, active)
        r² = sum_rows(zero(ρ), w) do i
            @inbounds begin
                x[i] = x[i] .+ _along.(α, y[i]) .+ _along.(ω, z[i])
                rᵢ = r[i] .- _along.(ω, t[i])
                p[i] = rᵢ .+ _along.(β, p[i] .- _along.(ω, v[i]))
                r[i] = rᵢ
                abs2.(rᵢ)
            end
        end
        ρ = ρ⁺
        iterations = ifelse.(active, oftype.(ρ, k), iterations)
        active = active .& (r² .> target) .& isfinite.(r²)
        any(active) || break
        # c ⟂ r leaves no step: once more from here with another shadow vector
        broken = active .& .!_usable.(β)
        if any(broken)
            active = active .& .!(broken .& restarted)
            any(active) || break
            restarted = restarted .| broken
            ρ = _shadow!(w, OtherShadow{eltype(c)}(), broken, ρ)
        end
    end
    iterations, r²
end
# begins the components `which` with the shadow vector `from`: p = r, and c⋅r in place of ρ
function _shadow!(w, from, which, ρ)
    (; c, p, r) = w.vectors
    cr = sum_rows(zero(eltype(r)), w) do i
        @inbounds begin
            cᵢ, rᵢ = from[i], r[i]
            c[i], p[i] = ifelse.(which, cᵢ, c[i]), ifelse.(which, rᵢ, p[i])
            cᵢ.*rᵢ
        end
    end
    ifelse.(which, cr, ρ)
end
# positive, not constant and the same on every run and backend: not orthogonal to a residual that solves meet in practice
struct OtherShadow{E} end
@inline Base.getindex(::OtherShadow{E}, i) where E = zero(E) .+ convert(eltype(E), _shadow_value(i))

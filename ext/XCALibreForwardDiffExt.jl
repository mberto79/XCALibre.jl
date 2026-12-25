module XCALibreForwardDiffExt

using XCALibre
using ForwardDiff: ForwardDiff, Dual, Partials, value, partials
import XCALibre.Equations: linear_solver, similar_system, _update_preconditioner!, solve_transpose!, adjoint_gradient
import XCALibre.Solve: solve_system!, setReference!
import XCALibre.Multithread: plain
using XCALibre.Equations: linsolve_transpose!, residual!, assemble_system!, product!
using XCALibre.Simulate: prepare_boundaries!, exchange!
using XCALibre.Mesh: with_value_type, n_owned_cells, global_cell_index, float_type
using XCALibre.ModelFramework: _A, _b, _nzval, _colval, _rowptr
using XCALibre.Multithread: foreach_cell
using XCALibre.Solve: FullPrecision, global_sum, global_max, global_norm, owned, residual

plain(x::Dual) = plain(value(x))

# NEW SECTION: the linear solve of an equation whose values carry derivatives

# A x = b in dual numbers, solved in plain ones: the values, then A ∂x = ∂b - ∂A x for each derivative with the same
# matrix and preconditioner, so no dual number enters a linear solver
struct DualEqn{E,S,M,P,F}
    eqn::E        # assembled in dual numbers
    seam::S       # what `plain` solves through
    mesh::M       # the mesh with fields in plain numbers
    plain::P
    φ::F          # its unknown
    ref_cell::Int # the mesh's first cell, 0 on the ranks that do not own it
end

function linear_solver(::Type{<:Dual{T,V}}, eqn, mesh, solver, preconditioner, unknown, region; kw...) where {T,V}
    solver.precision isa FullPrecision || throw(ArgumentError(
        "derivatives are solved in full precision: give `precision=FullPrecision()`, got $(nameof(typeof(solver.precision)))"))
    V === float_type(mesh) || throw(ArgumentError(
        "the dual numbers hold $V and the mesh $(float_type(mesh)): give first derivatives, in the float type of the mesh"))
    real = with_value_type(mesh, V)
    φ = ScalarField(real)
    twin, seam = similar_system(eqn, φ, real, solver; kw...)
    ref = something(findfirst(i -> global_cell_index(mesh, i) == 1, 1:n_owned_cells(mesh)), 0)
    eqn, DualEqn(eqn, seam, real, twin, φ, ref)
end

setReference!(d::DualEqn, ref, cellID) = d.ref_cell == 0 ? nothing : setReference!(d.eqn, ref, d.ref_cell)

function _update_preconditioner!(d::DualEqn, e)
    _nzval(_A(d.plain)) .= value.(_nzval(_A(d.eqn)))
    _update_preconditioner!(d.seam, d)
end

function solve_system!(mesh, d::DualEqn, setup, φ, component)
    A, b, terms = _A(d.plain), _b(d.plain, nothing), d.plain.equation.Fx # scratch between solves
    _nzval(A) .= value.(_nzval(_A(d.eqn)))
    b .= value.(_b(d.eqn, component))
    d.φ.values .= value.(φ.values)
    size = global_norm(owned(d.mesh, b), d.mesh)
    stats = solve_system!(d.mesh, d.seam, setup, d.φ, nothing)
    φ.values .= with_value.(φ.values, d.φ.values)
    for k ∈ 1:ForwardDiff.npartials(eltype(φ.values))
        tangent_rhs!(b, terms, _A(d.eqn), _b(d.eqn, component), φ.values, k)
        left, all = global_norm(owned(d.mesh, b), d.mesh), global_norm(owned(d.mesh, terms), d.mesh)
        if left ≤ 4eps(all) # round-off: its solution is zero, and its residual would never fall
            φ.values .= with_partial.(φ.values, zero(left), k)
            continue
        end
        s = size/all # in the size of the values, which `atol` is given for
        s = isfinite(s) && s > 0 ? s : one(s)
        b .*= s
        d.φ.values .= s .* partials.(φ.values, k)
        stats = worst(stats, solve_system!(d.mesh, d.seam, setup, d.φ, nothing; fresh=false))
        φ.values .= with_partial.(φ.values, d.φ.values ./ s, k)
    end
    stats
end

# r = ∂ₖb - ∂ₖA x, and the sum of the sizes of its terms
function tangent_rhs!(r, terms, A, b, x, k)
    nzval, colval, rowptr = _nzval(A), _colval(A), _rowptr(A)
    foreach_cell(r) do i
        @inbounds begin
            s = partials(b[i], k)
            t = abs(s)
            for nzi ∈ rowptr[i]:(rowptr[i+1] - 1)
                a = partials(nzval[nzi], k)*value(x[colval[nzi]])
                s -= a
                t += abs(a)
            end
            r[i], terms[i] = s, t
        end
    end
end

with_value(x::Dual{T}, v) where T = Dual{T}(v, partials(x))
with_partial(x::Dual{T}, ∂, k) where T = Dual{T}(value(x), Partials(Base.setindex(partials(x).values, ∂, k)))

# (initial, final residual, iterations, converged): a run has converged once its derivatives have
worst(a, b) = (max(a[1], b[1]), max(a[2], b[2]), a[3] + b[3], a[4] && b[4])

solve_transpose!(mesh, ::DualEqn, args...) = throw(ArgumentError(
    "the equation carries derivatives: solve its transpose in a case of plain numbers"))

# NEW SECTION: the discrete adjoint of a steady linear equation

function adjoint_gradient(case, objective, p::AbstractVector)
    e = linear_equation(run!(case(p)))
    φ, λ = e.unknown, zero(e.unknown)
    assemble_system!(e; relaxation=nothing)
    check_solved(e)
    linsolve_transpose!(λ, e, objective_derivative(objective, φ, e.mesh, p)).converged || throw(ArgumentError(
        "adjoint_gradient: the transposed solve of equation $(e.name) has not converged; give a larger `itmax` or another preconditioner"))
    # one tag for every case: that of a closure would compile the case again for each
    config = ForwardDiff.GradientConfig(adjoint_gradient, p)
    ForwardDiff.gradient(q -> lagrangian(linear_equation(case(q)), objective, φ, λ, q), p, config, Val(false))
end

constants(p, φ) = copyto!(similar(φ.values, eltype(p), length(p)), p) # on the device of φ

function objective_derivative(objective, φ, (; cells), p)
    g, at = similar(φ.values), constants(p, φ)
    foreach_cell(i -> @inbounds(g[i] = ForwardDiff.derivative(x -> objective(x, cells[i], at), φ[i])), φ)
    g
end

# Σ objective(φ) - λᵀ R(φ) at fixed φ and λ, whose derivative with respect to the parameters is dJ/dp
function lagrangian(e, objective, φ, λ, p)
    e.unknown.values .= φ.values
    R, at, m = residual!(zero(e.unknown), e), constants(p, φ), e.mesh
    cells = m.cells
    foreach_cell(i -> @inbounds(R[i] = objective(φ[i], cells[i], at) - λ[i]*R[i]), R)
    global_sum(sum(owned(m, R)), m)
end

function linear_equation(sim)
    regions = values(sim.regions)
    r = first(regions)
    length(regions) == 1 && length(r.equations) == 1 && only(r.equations).unknown isa AbstractScalarField || throw(ArgumentError(
        "adjoint_gradient takes a case of one region with one equation, of a scalar"))
    prepare_boundaries!(r)
    only(r.equations)
end

# R(φ + v) - R(φ) = A v only when the matrix holds the whole equation, and the equation is linear; and R(φ) = 0
function check_solved(e)
    φ, m = e.unknown, e.mesh
    v = zero(φ)
    size = 1 + global_max(maximum(abs, owned(m, φ); init=zero(eltype(φ.values))), m)
    v.values .= size .* sin.(φ.values .+ eachindex(φ.values)) # no smooth field, whose explicit part could vanish
    exchange!(m, v)
    R = residual!(zero(φ), e)
    φ0 = copy(φ.values)
    φ.values .+= v.values
    Rv = residual!(zero(φ), e)
    φ.values .= φ0
    Av = zero(φ)
    product!(Av, e, v)
    size_of(v) = global_norm(owned(m, v), m)
    off, all = size_of(Rv.values .- R.values .- Av.values), size_of(Av.values)
    off ≤ 1e4eps(max(all, size_of(R.values))) || throw(ArgumentError("the matrix of equation $(e.name) is not its derivative (they differ by " *
        "$(round(100off/all; sigdigits=2)) %): it is not linear, or has explicit terms (non-orthogonal correction, deferred convection)"))
    left = residual(e.seam, nothing)
    left ≤ e.setup.convergence || throw(ArgumentError("adjoint_gradient needs a converged run: the residual of equation " *
        "$(e.name) is $(round(left; sigdigits=2)), its `convergence` $(e.setup.convergence); give more iterations or a smaller `rtol`"))
end

end

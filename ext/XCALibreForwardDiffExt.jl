module XCALibreForwardDiffExt

using XCALibre
using ForwardDiff: ForwardDiff, Dual, Partials, value, partials
import XCALibre.Equations: mesh, linear_solver, similar_system, _update_preconditioner!, solve_transpose!, adjoint_gradient
import XCALibre.Solve: solve_system!, setReference!
import XCALibre.Multithread: plain
using LinearAlgebra: dot, norm, lu!, I
using SparseArrays: sparse
using SparseArrays.UMFPACK: UmfpackLU, umfpack_symbolic!
using XCALibre.Solve.Krylov: bicgstab
using XCALibre.Solve.ILUZero: ilu0
using Logging: with_logger, NullLogger
using ScopedValues: ScopedValue, with
using Adapt: adapt
using KernelAbstractions: CPU
using XCALibre.Driver: Driver, start_run!, start_up!, begin_step!, solve_step!, end_step!, steps
using XCALibre.Simulate: region_mesh
using XCALibre.ModelFramework: derived!
using XCALibre.Fields: arrays, wrote!
using XCALibre.Distribute: DistributedMesh
using XCALibre.Equations: CellSum, PatchSum, HostFields, contributions
using XCALibre.Equations: linsolve_transpose!, residual_transpose, residual!, assemble_system!, product!, transposed
using XCALibre.Discretise: ddt_scheme
using XCALibre.Simulate: prepare_boundaries!, exchange!
using XCALibre.Mesh: with_value_type, n_owned_cells, global_cell_index, float_type
using XCALibre.TimeIntegration
using XCALibre.TimeIntegration: tolerance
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
    typeof(plain(zero(V))) === float_type(mesh) || throw(ArgumentError(
        "the dual numbers hold $(typeof(plain(zero(V)))) and the mesh $(float_type(mesh)): give parameters of the float type of the mesh"))
    real = with_value_type(mesh, V)
    φ = ScalarField(real)
    twin, seam = similar_system(eqn, φ, real, solver; kw...)
    ref = something(findfirst(i -> global_cell_index(mesh, i) == 1, 1:n_owned_cells(mesh)), 0)
    eqn, DualEqn(eqn, seam, real, twin, φ, ref)
end

setReference!(d::DualEqn, ref, cellID) = d.ref_cell == 0 ? nothing : setReference!(d.eqn, ref, d.ref_cell)

function _update_preconditioner!(d::DualEqn, e)
    SWEEP[] && return nothing
    _nzval(_A(d.plain)) .= value.(_nzval(_A(d.eqn)))
    _update_preconditioner!(d.seam, d)
end

function solve_system!(mesh, d::DualEqn, setup, φ, component; fresh=true, renew=fresh)
    SWEEP[] && return sweep!(d, φ.values, component)
    A, b, terms = _A(d.plain), _b(d.plain, nothing), d.plain.equation.Fx # scratch between solves
    _nzval(A) .= value.(_nzval(_A(d.eqn)))
    b .= value.(_b(d.eqn, component))
    d.φ.values .= value.(φ.values)
    size = field_norm(d, b)
    stats = solve_system!(d.mesh, d.seam, setup, d.φ, nothing; fresh, renew)
    φ.values .= with_value.(φ.values, d.φ.values)
    for k ∈ 1:ForwardDiff.npartials(eltype(φ.values))
        tangent_rhs!(b, terms, _A(d.eqn), _b(d.eqn, component), φ.values, k)
        all = field_norm(d, terms)
        if is_roundoff(field_norm(d, b), all) # its solution is zero, and its residual would never fall
            φ.values .= with_partial.(φ.values, zero(all), k)
            continue
        end
        s = unit_scale(size, all)
        b .*= s
        d.φ.values .= s .* partials.(φ.values, k)
        stats = worst(stats, solve_system!(d.mesh, d.seam, setup, d.φ, nothing; fresh=false))
        φ.values .= with_partial.(φ.values, d.φ.values ./ s, k)
    end
    stats
end

field_norm(e, x) = global_norm(owned(e.mesh, x), e.mesh)
mesh(d::DualEqn) = d.mesh
is_roundoff(left, all) = left ≤ 4eps(all)
is_roundoff(::Dual, all) = false # its own derivatives may be more

# what brings a right-hand side of size `b` to `size`, that of the run, for which `atol` is given
function unit_scale(size, b)
    s = plain(size)/plain(b)
    isfinite(s) && s > 0 ? s : one(s)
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

# NEW SECTION: the discrete adjoint of a steady equation

function adjoint_gradient(case, objective, p::AbstractVector; passes=1000)
    # one tag for every case: that of a closure would compile the case again for each
    config = ForwardDiff.GradientConfig(adjoint_gradient, p)
    sim = run!(case(p))
    e = linear_equation(sim)
    tol = minimum(tolerance(c, e.name) for c ∈ sim.time.stop_when if c isa Converged; init=1e-7)
    φ, λ = e.unknown, zero(e.unknown)
    assemble_system!(e; relaxation=nothing)
    check_solved(e, tol)
    g = objective_derivative(objective, φ, e.mesh, p)
    v = direction(sin, e)
    dual = case(eltype(config.duals).(p))
    Jv = residual_derivative(dual, e.clock, φ, v)
    if matrix_is_derivative(e, v, Jv)
        s = unit_scale(field_norm(e, _b(e.eqn, nothing)), field_norm(e, g))
        converged = linsolve_transpose!(λ, e, s .* g).converged
        λ.values ./= s
    else
        Jᵀ = residual_transpose(e)
        check_transpose(e, Jᵀ, v, Jv)
        converged = solve_adjoint!(λ, e, Jᵀ, g, tol, passes)
    end
    converged || throw(ArgumentError("adjoint_gradient: the adjoint of equation $(e.name) has not converged; give more `passes`, " *
        "a larger `itmax`, another preconditioner or a smaller `relax`"))
    ForwardDiff.gradient(q -> lagrangian(case(q), e.clock, objective, φ, λ, q), p, config, Val(false))
end

constants(p, φ) = copyto!(similar(φ.values, eltype(p), length(p)), p) # on the device of φ

function objective_derivative(objective, φ, (; cells), p)
    g, at = similar(φ.values), constants(p, φ)
    foreach_cell(i -> @inbounds(g[i] = ForwardDiff.derivative(x -> objective(x, cells[i], at), φ[i])), φ)
    g
end

# Σ objective(φ) - λᵀ R(φ) at fixed φ and λ, whose derivative with respect to the parameters is dJ/dp
function lagrangian(sim, clock, objective, φ, λ, p)
    e = equation_at(sim, clock, eltype(p).(φ.values))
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
    e = only(r.equations)
    Equations._has_matrix(e) && (isnothing(e.levels.term) || ddt_scheme(e.levels.term.type) isa SteadyState) || throw(ArgumentError(
        "adjoint_gradient takes a steady equation, and $(e.name) is solved in time"))
    prepare_boundaries!(r)
    e
end

# the equation of a case that has not run, at the time of `clock` (a steady run counts its iterations in it), its unknown `x`
# and its coefficients those that a pass of the run makes from them
function equation_at(sim, clock, x)
    e = linear_equation(sim)
    φ = e.unknown
    φ.values .= x
    pass!(sim, [φ.values], clock)
    φ.values .= x
    wrote!(φ)
    run = first(sim.runs)
    Driver._launched(() -> foreach(derived!, (run.algorithm.models..., run.algorithm)), run) # the properties at x, not at what the pass left
    set_clock!(e.clock, clock)
    prepare_boundaries!(first(sim.runs).region)
    e
end
set_clock!(c, at) = foreach(f -> setfield!(c, f, getfield(at, f)), (:time, :dt, :step))

function check_solved(e, tol)
    left = residual(e.method.seam, nothing)
    left ≤ tol || throw(ArgumentError("adjoint_gradient needs a converged run: the residual of equation " *
        "$(e.name) is $(round(left; sigdigits=2)), the run converges at $tol; give more iterations or a smaller `rtol`"))
end

# a direction without the smoothness that could hide an explicit part
function direction(f, e)
    v = zero(e.unknown)
    v.values .= f.(eachindex(v.values))
    exchange!(e.mesh, v)
    v
end

# J v = ∂R/∂φ v, from the residual of the equation of the case `dual` in dual numbers
function residual_derivative(dual, clock, φ, v)
    D = eltype(linear_equation(dual).unknown.values)
    e = equation_at(dual, clock, with_partial.(D.(φ.values), v.values, 1))
    partials.(residual!(zero(e.unknown), e).values, 1)
end

# only when the matrix holds the whole equation, and the equation is linear
function matrix_is_derivative(e, v, Jv)
    Av = zero(e.unknown)
    product!(Av, e, v)
    field_norm(e, Jv .- Av.values) ≤ 1e4eps(field_norm(e, Av.values))
end

# Jᵀλ = g in passes with the matrix of the run, relaxed as it was: they converge when those of the run do
function solve_adjoint!(λ, e, Jᵀ, g, tol, passes)
    m, setup, δ, r = e.mesh, e.method.setup, zero(λ), zero(λ)
    assemble_system!(e)
    size, α = field_norm(e, _b(e.eqn, nothing)), e.method.relaxation isa FieldRelaxation ? setup.relax : one(setup.relax)
    system = transposed(e.eqn, δ, m, setup)
    for pass ∈ 1:passes
        product!(r, Jᵀ, λ)
        r.values .= g .- r.values
        left = field_norm(e, r.values)
        left ≤ tol*field_norm(e, g) && return true
        isfinite(left) || return false
        s = unit_scale(size, left)
        _b(system) .= s .* r.values
        fill!(δ.values, 0)
        solve_system!(m, system, setup, δ, nothing; fresh=pass == 1)
        λ.values .+= α/s .* δ.values
    end
    false
end

# ⟨w, J v⟩ = ⟨Jᵀw, v⟩: a reverse pass that went wrong would say nothing
function check_transpose(e, Jᵀ, v, Jv)
    w, Jᵀw = direction(cos, e), zero(e.unknown)
    product!(Jᵀw, Jᵀ, w)
    a, b = dot(w.values, Jv), dot(Jᵀw.values, v.values)
    abs(a - b) ≤ sqrt(eps(typeof(a)))*field_norm(e, w.values)*field_norm(e, Jv) || error("adjoint_gradient: the reverse pass of equation " *
        "$(e.name) disagrees with dual numbers ($b, $a): not a gradient to trust; report it with the versions of Enzyme and Julia")
end

include("flow_adjoint.jl")

end

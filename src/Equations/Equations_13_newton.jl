export newton!, FullStep, Backtracking

# NEW SECTION: what the user gives

"""
    FullStep()
    Backtracking(; shrink=0.5, trials=8)

The length of a step of [`newton!`](@ref): whole, or shortened by `shrink` until the residual falls, at most `trials` times.
"""
struct FullStep end
@kwdef struct Backtracking
    shrink::Float64 = 0.5
    trials::Int = 8
end
_trials(::FullStep) = 1
_trials(s::Backtracking) = s.trials
_shrink(::FullStep) = 1.0
_shrink(s::Backtracking) = s.shrink

"""
    newton!(system; rtol=1e-8, atol=0.0, iterations=20, step=Backtracking(), linear_rtol=1e-3, reference=(;))
    newton!(update, system; ...)

Solves the equations of a [`System`](@ref), nonlinear or not, by Newton's method: `J δ = -R(φ)`, `φ ← φ + αδ`, `R` the residual of the
equations with their time derivatives. `update()` runs before each evaluation of `R`, to set what the terms read from the unknowns:

    system = System(u_eqn, p_eqn)
    newton!(system) do
        grad!(∇p)
        div!(div_u, flux_u, mesh)
    end

Coefficients given as functions (`Laplacian(φ -> 1 + φ^2, φ)`, `Time(θ, h)`) and the terms marked `Implicit` or `Explicit` on another unknown
follow by themselves. `J` is never formed: the solver of the system takes its action from differences of `R`, preconditioned by the
matrices of the equations, so its result does not depend on how much of `J` they hold.

It stops when the residual, each equation over its diagonal and the size of its unknown, falls by `rtol` or to `atol`, or after
`iterations` steps; `linear_rtol` is the reduction of the linear solve in each. `reference=(p=0.0,)` sets an unknown that is known up to
a constant in cell 1. Returns `(; converged, iterations, residual, linear_iterations)`.
"""
newton!(s::System; kw...) = newton!(() -> nothing, s; kw...)
function newton!(update, s::System; rtol=1e-8, atol=0.0, iterations=20, step=Backtracking(), linear_rtol=_linear_rtol(s.blocks), reference=(;))
    isnothing(s.work[]) && (s.work[] = NewtonWork(s))
    _newton!(update, s, s.work[]; rtol, atol, iterations, step, linear_rtol, reference)
end
_linear_rtol(b::FieldSplit) = b.rtol
_linear_rtol(b::BlockSystem) = 1e-3

# NEW SECTION: the unknowns of a system as one vector

# what `newton!` keeps between calls. The vectors hold the rows of the solved components one after the other; a residual there is over
# `scale`, the diagonal of its row times `sizes`, the size of its unknown
struct NewtonWork{P,S,F,V,K}
    preconditioner::P
    start::S # the unknowns at the start of a step
    residual::S
    faces::F # the face fluxes of each equation
    rows::Vector{UnitRange{Int}}
    counts::Vector{Int} # of rows on every rank
    sizes::Vector{Float64}
    scale::V
    r::V # the residual at the start of a step
    krylov::K
end
function NewtonWork(s::System)
    equations = values(s.equations)
    m, like = mesh(first(equations)), first(arrays(first(equations).unknown))
    refuse_derivatives(m, "newton! or FieldSplit()")
    lengths = [length(owned(m, a)) for e ∈ equations for a ∈ solved_arrays(e, e.unknown)]
    rows = [stop - n + 1:stop for (n, stop) ∈ zip(lengths, cumsum(lengths))]
    krylov = FlexibleGCR(like, sum(lengths), s.blocks isa FieldSplit ? s.blocks.memory : FieldSplit().memory)
    fields() = map(e -> zero(e.unknown), equations)
    NewtonWork(_preconditioner(s.blocks, equations), fields(), fields(), map(e -> _face_buffer(e.unknown, m), equations), rows,
        global_sum(lengths, m), ones(length(rows)), similar(krylov.x), similar(krylov.x), krylov)
end

# the arrays of a field like the unknown of `e` that the equation solves
solved_arrays(e, φ) = arrays(φ)[eachindex(e.stats)]
solved_arrays(e, φ::AbstractScalarField) = map(_ -> φ.values, e.stats) # the same for every component
unknowns(equations) = map(e -> e.unknown, equations)
# f(row values of v, array) for each solved array of `fields`, one per equation, `v` a vector over the rows
function each_component(f, v, w, equations, fields)
    k = 0
    for (e, φ) ∈ zip(equations, fields), a ∈ solved_arrays(e, φ)
        k += 1
        f(view(v, w.rows[k]), owned(mesh(e), a))
    end
end
gather!(v, w, equations, fields) = (each_component(copyto!, v, w, equations, fields); v)
# root mean square of the rows of each component
function component_sizes(v, w, m)
    sums = global_sum([Float64(sum(abs2, view(v, r))) for r ∈ w.rows], m)
    sqrt.(sums ./ w.counts)
end

# φ = start + α z
function move!(w, equations, α, z)
    foreach((e, φ⁰) -> e.unknown .= φ⁰, equations, w.start)
    each_component((z, a) -> foreach_cell(i -> (@inbounds a[i] += α*z[i]; nothing), a), z, w, equations, unknowns(equations))
    foreach(e -> exchange!(mesh(e), e.unknown), equations)
end

# the residual of every equation at the current unknowns, with its time derivative
function residual!(v, update, w::NewtonWork, equations)
    update()
    for (e, R, F) ∈ zip(equations, w.residual, w.faces)
        residual!(R, e; buffer=F)
        t = e.levels.term
        isnothing(t) || _add_cells!(R, e.unknown, (t,), (), mesh(e).cells, StepData(e.clock), e.levels.old, e.levels.coefficient)
    end
    gather!(v, w, equations, w.residual)
    v ./= w.scale
end

# NEW SECTION: the iterations

function _newton!(update, s, w; rtol, atol, iterations, step, linear_rtol, reference)
    (; krylov, preconditioner) = w
    equations = values(s.equations)
    m, t0 = mesh(first(equations)), device_time(first(equations).unknown)
    F = value_type(m)
    foreach(_keep_start!, equations)
    update()
    linearise!(preconditioner, equations, reference)
    ρ₀ = ρ = global_norm(scaled_residual!(w, equations, update), m)
    initial, target = component_sizes(w.r, w, m), max(F(rtol)*ρ₀, F(atol), 10eps(F)*sqrt(F(sum(w.counts)))) # or to round-off
    n = linear = 0
    while isfinite(ρ) && ρ > target && n < iterations
        n > 0 && linearise!(preconditioner, equations, reference)
        foreach((φ⁰, e) -> copyto!(φ⁰, e.unknown), w.start, equations)
        @. krylov.r = -w.r
        used, _ = flexible_solve!(krylov, m; rtol=F(linear_rtol), itmax=_itmax(s.blocks)) do z, q, r, ρ
            precondition!(z, q, r, inv(ρ), preconditioner, w, equations, update)
            jacobian_product!(q, z, update, w, equations)
        end
        n, linear, ρ⁺, α = n + 1, linear + used, ρ, one(F)
        for _ ∈ 1:_trials(step)
            move!(w, equations, α, krylov.x)
            foreach(finish_solve!, equations)
            ρ⁺ = global_norm(residual!(krylov.r, update, w, equations), m)
            ρ⁺ < ρ && break
            α *= F(_shrink(step))
        end
        if !(ρ⁺ < ρ) && step isa Backtracking # no step along δ helps
            move!(w, equations, zero(F), krylov.x)
            update()
            break
        end
        ρ = ρ⁺
        w.r .= krylov.r
    end
    foreach(((name, value),) -> anchor!(m, s.equations[name].unknown, value), pairs(reference))
    seconds, k = device_time(first(equations).unknown) - t0, 0
    for e ∈ equations
        keep_stats!(e, F.(initial[k .+ eachindex(e.stats)]), linear, ρ/max(ρ₀, floatmin(F)), ρ <= target, seconds)
        k += length(e.stats)
    end
    (; converged=ρ <= target, iterations=n, residual=ρ, linear_iterations=linear)
end
_itmax(b::FieldSplit) = b.itmax
_itmax(b::BlockSystem) = Int(b.setup.itmax)

# w.r, and the scales it is over: a residual over the diagonal of its row is a change of the unknown; the size is that of the unknown,
# or of this change from zero
function scaled_residual!(w, equations, update)
    m, r = mesh(first(equations)), w.r
    fill!(w.scale, 1)
    residual!(r, update, w, equations)
    diagonals!(w.scale, w.preconditioner, w, equations)
    @. w.scale = ifelse(iszero(w.scale), one(w.scale), abs(w.scale))
    @. r = r/w.scale
    change = component_sizes(r, w, m)
    size, k = component_sizes(gather!(w.krylov.r, w, equations, unknowns(equations)), w, m), 0
    for e ∈ equations
        of = k .+ eachindex(e.stats) # the components of a vector are of one size
        s = max(maximum(size[of]), maximum(change[of]))
        w.sizes[of] .= s > 0 ? s : 1.0
        k = last(of)
    end
    for (rows, s) ∈ zip(w.rows, eltype(r).(w.sizes))
        view(w.scale, rows) .*= s
        view(r, rows) ./= s
    end
    r
end

# q = J z from the change of the residual over a step along z, √ε of the size of the unknowns
function jacobian_product!(q, z, update, w, equations)
    F = eltype(z)
    size = F(maximum(component_sizes(z, w, mesh(first(equations))) ./ w.sizes))
    iszero(size) && return fill!(q, 0)
    h = sqrt(eps(F))/size
    move!(w, equations, h, z)
    residual!(q, update, w, equations)
    @. q = (q - w.r)/h
end

# NEW SECTION: the preconditioners: z ≈ size K⁻¹r

# a solve of each equation in turn, with what those before it leave
struct SplitSolves{S<:Tuple}
    systems::S
end
_preconditioner(::FieldSplit, equations) = SplitSolves(map(AssembledSystem, equations))
linearise!(p::SplitSolves, equations, reference) = foreach((s, e) -> assemble!(s; reference=get(reference, e.name, nothing)), p.systems, equations)
diagonals!(v, p::SplitSolves, w, equations) = gather!(v, w, equations, map(s -> s.diagonal, p.systems))
function precondition!(z, q, r, size, p::SplitSolves, w, equations, update)
    fill!(z, 0)
    fill!(q, 0)
    k = 0
    for (s, e) ∈ zip(p.systems, equations)
        k > 0 && jacobian_product!(q, z, update, w, equations)
        rows = view(w.rows, k .+ eachindex(e.stats))
        for (b, at) ∈ zip(solved_arrays(e, rhs(e)), rows)
            owned(mesh(e), b) .= view(w.scale, at) .* (size .* view(r, at) .- view(q, at))
        end
        solve!(s)
        foreach((a, at) -> copyto!(view(z, at), owned(mesh(e), a)), solved_arrays(e, e.unknown), rows)
        k += length(rows)
    end
end

# the matrix of blocks of a system of scalars
_preconditioner(b::BlockSystem, equations) = b
linearise!(b::BlockSystem, equations, reference) =
    foreach(((k, e),) -> _assemble_row!(b, mesh(e), k, e, unknowns(equations), get(reference, e.name, nothing)), enumerate(equations))
function diagonals!(v, (; matrix)::BlockSystem, w, equations)
    (; nzval, diag_nz) = matrix
    for (k, rows) ∈ enumerate(w.rows)
        a = view(v, rows)
        foreach_cell(a) do i
            B = nzval[diag_nz[i]]
            a[i] = iszero(B[k, k]) ? maximum(abs, B[k, :]) : B[k, k] # a constraint has none
        end
    end
end
function precondition!(z, q, r, size, b::BlockSystem, w, equations, update)
    N = length(equations)
    @. q = size*w.scale*r
    foreach(((k, rows),) -> set_component!(b.b, view(q, rows), k, N), enumerate(w.rows))
    solve_from_zero!(b)
    foreach(((k, rows),) -> get_component!(view(z, rows), b.x, k, N), enumerate(w.rows))
end

# `e` with a matrix, a linear solver and a preconditioner of its own, on the same pattern
function own_storage(e::Equation; petsc_options="")
    storage = _new_storage(e.unknown, with_new_matrix(sparsity(e.eqn.equation)), residual_scratch(e.eqn.equation), mesh(e))
    eqn, seam = _system(nothing, e.eqn.model, e.unknown, mesh(e), e.bcs, nothing; e.name, solver=e.method.setup, storage,
        preconditioner=Own(), petsc_options)
    e = @set e.eqn = eqn
    @set e.method.seam = seam
end

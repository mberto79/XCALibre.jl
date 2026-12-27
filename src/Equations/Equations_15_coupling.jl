# NEW SECTION: the assembled system of an equation, applied and solved many times

# the matrix of an equation kept for products and solves with several right-hand sides (the blocks of a coupled solver):
# `diagonal` holds that of each component of a vector, whose conditions may differ; `uniform` when they do not
mutable struct AssembledSystem{E,D}
    const equation::E
    const diagonal::D
    uniform::Bool
    fresh::Bool # no solve since `assemble!`
end
AssembledSystem(e::Equation) = AssembledSystem(e, zero(e.unknown), true, true)
nonvalue(@nospecialize(T::Type{<:AssembledSystem})) = true

_directions(e::Equation{<:AbstractScalarField}) = (nothing,)
_directions(e::Equation{<:AbstractVectorField}) = (XDir(), YDir(), ZDir())[eachindex(e.stats)]
_diagonal_of(s, k) = Stash(s.equation.eqn.equation.diag_nz, arrays(s.diagonal)[k])

"""
    assemble!(s::AssembledSystem, sources...; reference=nothing)

Assembles the equation of `s` with its conditions and relaxation; its right-hand side holds every component. The gradient given
to it as `grad` is that of the current unknown, and its preconditioner `Own()`. Returns the residual of each
component at the current values, as `solve!` reports it.
"""
function assemble!(s::AssembledSystem, extra...; reference=nothing)
    e = s.equation
    e.unknown isa AbstractScalarField && _keep_start!(e)
    _assemble!(e, extra)
    residuals = map(enumerate(_directions(e))) do (k, dir)
        _component_system!(e, parts(e.unknown)[k], dir, k == 1; reference)
        stash!(_diagonal_of(s, k), _nzval(_A(e.eqn)))
        residual(e.method.seam, dir)
    end
    _remove_turned!(e)
    D = map(d -> owned(e, d), arrays(s.diagonal)[eachindex(residuals)])
    s.uniform = length(D) == 1 || !global_any(any(d -> mapreduce(!=, |, d, D[1]), Base.tail(D)), mesh(e))
    s.fresh = true
    residuals
end

"""
    product!(y, s::AssembledSystem, φ)
    product!(y, eqn, φ)

`y = A φ`, `A` the matrix of `s`, or of a scalar equation as it is assembled now, and `φ` a field like its unknown with current ghost cells.
"""
product!(y, s::AssembledSystem, φ) = (_product!(y, neighbour_sum(s.equation, φ), s.diagonal, φ); add_turned!(y, s.equation, φ))
product!(y, e::Equation{<:AbstractScalarField}, φ) = _product!(y, neighbour_sum(e, φ), diagonal(e), φ)
_product!(y, ΣN, D, φ) = foreach_cell(i -> @inbounds(y[i] = ΣN[i] + D[i] .* φ[i]), y)

"""
    solve!(s::AssembledSystem)

Solves the equation of `s` for its unknown from zero, with the right-hand side as it is and the solver settings of the equation.
"""
function solve!(s::AssembledSystem; setup=s.equation.method.setup)
    e = s.equation
    for (k, dir) ∈ enumerate(_directions(e))
        s.uniform || unstash!(_diagonal_of(s, k), _nzval(_A(e.eqn)))
        _linear_solve!(e, parts(e.unknown)[k], dir, solve_from_zero!; setup, fresh=(s.fresh && k == 1) || !s.uniform)
    end
    s.fresh = false
    nothing
end

# the statistics of an equation solved together with others, from the residuals `initial` of its components and the
# iterations, the reduction of the residual and whether it converged, common to all
keep_stats!(e::Equation, initial, iterations, reduction, converged, seconds) =
    _keep!(e.state, Tuple(map(r -> SolveStats(r, r*oftype(r, reduction), iterations, converged, seconds), initial)))

# NEW SECTION: scalar equations of several meshes solved together

# the equations of `systems`, one mesh each: A_k φ_k = b_k + what the unknowns of the others add to the row of each cell,
# `exchange!(b, k, sign)`, which reads them from their fields; b_k holds it at the values the equations are assembled at
struct JointSystem{X,K<:FlexibleGCR}
    systems::Vector{AssembledSystem}
    exchange!::X
    start::Vector{AbstractScalarField} # the unknowns at assembly
    product::Vector{AbstractScalarField}
    rows::Vector{UnitRange{Int}} # of each in the Krylov vectors
    krylov::K
end
function JointSystem(equations, exchange!; memory)
    allunique(objectid(e.eqn.equation) for e ∈ equations) || throw(ArgumentError("the interfaces join two equations of one region, " *
        "$(join((e.name for e ∈ equations), ", ")), which share the storage of a matrix: give `coupling=Partitioned(passes=n)`"))
    systems = AssembledSystem[AssembledSystem(e) for e ∈ equations]
    sizes = [length(owned(e, e.unknown)) for e ∈ equations]
    rows = [stop - n + 1:stop for (n, stop) ∈ zip(sizes, cumsum(sizes))]
    like() = AbstractScalarField[zero(e.unknown) for e ∈ equations]
    JointSystem(systems, exchange!, like(), like(), rows, FlexibleGCR(first(equations).unknown.values, sum(sizes), memory))
end

"""
    assemble!(j::JointSystem)

Assembles each equation at the current unknowns, its conditions with the values the others last gave it.
"""
assemble!(j::JointSystem) = map(s -> only(assemble!(s)), j.systems)

"""
    solve!(j::JointSystem, residuals; rtol, itmax)

Solves the assembled equations together, to the reduction `rtol` of the residual over all of them or to the `atol` of the solver
settings of each, by a flexible Krylov method preconditioned with the solves of each equation in turn. `residuals` are
those `assemble!` returned.
"""
function solve!(j::JointSystem, residuals; rtol, itmax)
    (; systems, start, product, rows, krylov) = j
    e₁ = first(systems).equation
    m, t0 = mesh(e₁), device_time(e₁.unknown)
    foreach_equation(j) do k, e, φ
        product!(product[k], systems[k], φ)
        start[k] .= φ
    end
    residual(k, e) = Base.broadcasted(-, owned(e, rhs(e)), owned(e, product[k]))
    # `atol` of each measures its residual over the diagonal, in the unit of its unknown
    joint_norm!((k, e, φ) -> Base.broadcasted(/, residual(k, e), owned(e, systems[k].diagonal)), krylov.x, j)
    enough = minimum(eachindex(systems)) do k
        δ = global_norm(view(krylov.x, rows[k]), m)
        δ > 0 ? systems[k].equation.method.setup.atol/δ : oftype(δ, Inf)
    end
    size = joint_norm!((k, e, φ) -> Base.broadcasted(*, owned(e, systems[k].diagonal), owned(e, φ)), krylov.x, j)
    ρ₀ = joint_norm!((k, e, φ) -> residual(k, e), krylov.r, j)
    F = typeof(ρ₀)
    target = ρ₀ > 0 ? max(F(rtol), F(enough), 10eps(F)*size/ρ₀) : one(F)
    target < 1 && condense!(j)
    iterations, reduction = flexible_solve!((z, q, r, ρ) -> sweep!(z, q, r, max(size, ρ₀)/ρ, j), krylov, m; rtol=target, itmax)
    reduction ≤ target || @warn "the coupled solve of $(join((s.equation.name for s ∈ systems), ", ")) did not converge in $iterations iterations: " *
        "the residual fell to $(Float64(reduction)) of its start, not $(Float64(target)): give its regions a smaller `rtol`, or `Monolithic` a larger `itmax`" maxlog=10
    foreach_equation(j) do k, e, φ
        unstash!(_diagonal_of(systems[k], 1), _nzval(_A(e.eqn)))
        φ .= start[k]
        owned(e, φ) .+= view(krylov.x, rows[k])
        exchange!(mesh(e), φ)
        finish_solve!(e)
    end
    seconds = device_time(e₁.unknown) - t0
    foreach((s, r) -> keep_stats!(s.equation, (r,), iterations, reduction, reduction ≤ target, seconds), systems, residuals)
end
# v ← f(k, equation, unknown) over the rows of each, and its norm
function joint_norm!(f, v, j)
    foreach_equation((k, e, φ) -> view(v, j.rows[k]) .= f(k, e, φ), j)
    global_norm(v, mesh(first(j.systems).equation))
end
foreach_equation(f, j) = foreach(k -> (e = j.systems[k].equation; f(k, e, e.unknown)), eachindex(j.systems))

# the solves of the sweep take the diagonal of the Schur complement of the equations before each, its rows summed: A_k less what those
# give back when its unknown changes uniformly, but never below the sum of the neighbours, that of a region left alone. The slowest
# change of the fields then crosses the interfaces in one sweep, on any mesh
function condense!((; systems, exchange!)::JointSystem)
    equations = [s.equation for s ∈ systems]
    for k ∈ 2:length(equations)
        e = equations[k]
        foreach(e -> fill!(e.unknown.values, 0), equations)
        fill!(e.unknown.values, 1)
        for i ∈ (1:k-1..., k-2:-1:1...) # forward and backward substitution
            fill!(rhs(equations[i]), 0)
            exchange!(rhs(equations[i]), i, 1)
            solve!(systems[i]; setup=probing(equations[i].method.setup))
        end
        back, rows, D = rhs(e), row_sum(e), diagonal(e)
        fill!(e.unknown.values, 0)
        fill!(back, 0)
        exchange!(back, k, 1)
        foreach_cell(i -> @inbounds(back[i] = D[i] - clamp(back[i], zero(D[i]), max(rows[i], zero(D[i])))), back)
        unstash!(Stash(e.eqn.equation.diag_nz, back), _nzval(_A(e.eqn)))
        _update_preconditioner!(e)
    end
end

# what is left of a uniform change at an interface is small beside the conductance of its faces
probing(setup) = (tight = @set setup.rtol = oftype(setup.rtol, 1e-3); @set tight.atol = zero(tight.atol))

# z ≈ scale K⁻¹r, a solve of each equation with what those before it add, and its image q = K z
function sweep!(z, q, r, scale, j)
    (; systems, exchange!, product, rows) = j
    foreach_equation((k, e, φ) -> fill!(φ.values, 0), j)
    foreach_equation(j) do k, e, φ
        b = rhs(e)
        owned(e, b) .= scale.*view(r, rows[k])
        exchange!(b, k, 1)
        solve!(systems[k])
        view(z, rows[k]) .= owned(e, φ)
    end
    foreach_equation(j) do k, e, φ
        product!(product[k], systems[k], φ)
        exchange!(product[k], k, -1)
        view(q, rows[k]) .= owned(e, product[k])
    end
end

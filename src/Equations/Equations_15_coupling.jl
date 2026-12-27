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
    mesh = e.mesh
    D = map(d -> owned(mesh, d), arrays(s.diagonal)[eachindex(residuals)])
    s.uniform = length(D) == 1 || !global_any(any(d -> mapreduce(!=, |, d, D[1]), Base.tail(D)), mesh)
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
function solve!(s::AssembledSystem)
    e = s.equation
    for (k, dir) ∈ enumerate(_directions(e))
        s.uniform || unstash!(_diagonal_of(s, k), _nzval(_A(e.eqn)))
        _linear_solve!(e, parts(e.unknown)[k], dir, solve_from_zero!; fresh=(s.fresh && k == 1) || !s.uniform)
    end
    s.fresh = false
    nothing
end

# the statistics of an equation solved together with others, from the residuals `initial` of its components and the
# iterations, the reduction of the residual and whether it converged, common to all
keep_stats!(e::Equation, initial, iterations, reduction, converged, seconds) =
    _keep!(e.state, Tuple(map(r -> SolveStats(r, r*oftype(r, reduction), iterations, converged, seconds), initial)))

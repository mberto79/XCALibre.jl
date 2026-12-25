export linsolve_transpose!, adjoint_gradient

"""
    linsolve_transpose!(λ, eqn, g)

Solves `Aᵀλ = g` for the cell field `λ` from its current values, `A` being the matrix of the bound scalar equation `eqn`
as it is assembled now and `g` a cell array, with the solver settings of `eqn` (through PETSc on a distributed mesh).
Returns its `SolveStats`, without residuals on a distributed mesh.
"""
function linsolve_transpose!(λ, e::Equation{<:AbstractScalarField}, g)
    _need_matrix(e)
    t0 = device_time(λ)
    _stats(_linear_solve!(e, λ, g, solve_transpose!), e, t0)
end

# the pattern of a finite-volume matrix is symmetric, so its transpose is a system like any other
function solve_transpose!(mesh, eqn::ModelEquation, setup, λ, g)
    system, _ = similar_system(eqn, λ, mesh, setup)
    transpose_values!(_nzval(_A(system)), _A(eqn))
    copyto!(_b(system), g)
    update_preconditioner!(system.preconditioner, mesh)
    solve_system!(mesh, system, setup, λ, nothing)
end

"""
    adjoint_gradient(case, objective, p)

The gradient with respect to the parameters `p` (a vector) of `J = Σ_cells objective(φ, cell, p)`, φ being the solution
of the steady linear equation of the simulation `case(p)`, by the discrete adjoint: one run, one solve with the transposed
matrix, `Aᵀλ = ∂J/∂φ`, and one residual per few parameters, `dJ/dp = ∂J/∂p - λᵀ ∂R/∂p`. Needs `using ForwardDiff`.

`case(p)` returns a `Simulation` that has not run, made with `value_type=eltype(p)`, `output=nothing` and solver
tolerances as tight as the gradient has to be. `objective` is a function of numbers: `cell` has a `centre` and a
`volume`. The equation must be the only one of the case, with coefficients that its model sets in `setup` and that do not
depend on φ, and implicit in all its terms: a correction read from the last φ (a `Corrected()` Laplacian on a
non-orthogonal mesh, a deferred convection scheme) is refused with an error, and so is a run that has not converged. Its
boundary conditions must fix the level of φ: the `reference` of a `solve!` is not seen.
"""
adjoint_gradient(args...) = throw(ArgumentError(
    "adjoint_gradient(case, objective, p) needs ForwardDiff.jl (`using ForwardDiff`) and a vector of parameters `p`"))

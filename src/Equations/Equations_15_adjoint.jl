export linsolve_transpose!, residual_transpose, adjoint_gradient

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

function solve_transpose!(mesh, eqn::ModelEquation, setup, λ, g)
    system = transposed(eqn, λ, mesh, setup)
    copyto!(_b(system), g)
    solve_system!(mesh, system, setup, λ, nothing)
end

# Aᵀλ = b, ready to solve: the pattern of a finite-volume matrix is symmetric, so its transpose is a system like any other
function transposed(eqn::ModelEquation, λ, mesh, setup)
    system, _ = similar_system(eqn, λ, mesh, setup)
    transpose_values!(_nzval(_A(system)), _A(eqn))
    update_preconditioner!(system.preconditioner, mesh)
    system
end

"""
    residual_transpose(eqn)

The transposed derivative `Jᵀ = (∂R/∂φ)ᵀ` of the residual `R` of the bound scalar equation `eqn` with respect to its unknown φ,
explicit terms included (non-orthogonal correction, deferred convection, limiters), as an operator:
`product!(v, Jᵀ, λ)` gives `v = Jᵀλ` at the current φ, by one reverse pass of Enzyme.jl through `residual!`, on the backend of the
mesh. It holds a second copy of the fields and of the mesh. Needs `using Enzyme`. The coefficients, the sources that other
fields give and the numbers of the conditions are held constant. Refused with the reason: a distributed mesh, terms on
another unknown, a condition that reads the last φ or values gathered per cell (wall functions), and a gradient that something else refreshes.
"""
residual_transpose(e) = throw(ArgumentError("equation $(e.name): the derivative of its residual is not its matrix (explicit terms or a " *
    "non-linear equation) and needs a reverse pass: `using Enzyme`"))

"""
    adjoint_gradient(case, objective, p; passes=1000)

The gradient with respect to the parameters `p` (a vector) of `J = Σ_cells objective(φ, cell, p)`, φ being the solution
of the steady equation of the simulation `case(p)`, by the discrete adjoint: one run, one solve with the transposed
matrix, `Aᵀλ = ∂J/∂φ`, and one residual per few parameters, `dJ/dp = ∂J/∂p - λᵀ ∂R/∂p`. Needs `using ForwardDiff`.

`case(p)` returns a `Simulation` that has not run, made with `value_type=eltype(p)`, `output=nothing` and solver
tolerances as tight as the gradient has to be. `objective` is a function of numbers: `cell` has a `centre` and a
`volume`. The equation must be the only one of the case, steady, with coefficients that its model sets in `setup` and that
do not depend on φ. Where it has explicit terms, a correction read from the last φ (a `Corrected()` Laplacian on a
non-orthogonal mesh, a deferred convection scheme), the adjoint is solved in at most `passes` passes, about as many as the
run takes, with [`residual_transpose`](@ref): add `using Enzyme`. A run that has not converged is refused with an
error. Its boundary conditions must fix the level of φ: the `reference` of a `solve!` is not seen.
"""
adjoint_gradient(args...; kw...) = throw(ArgumentError(
    "adjoint_gradient(case, objective, p) needs ForwardDiff.jl (`using ForwardDiff`) and a vector of parameters `p`"))

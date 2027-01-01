export linsolve_transpose!, residual_transpose, adjoint_gradient, CellSum, PatchSum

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
`XCALibre.Equations.product!(v, Jᵀ, λ)` gives `v = Jᵀλ` at the current φ, by one reverse pass of Enzyme.jl through `residual!`, on the backend of the
mesh. It holds a second copy of the fields and of the mesh. Needs `using Enzyme`. The coefficients, the sources that other
fields give and the numbers of the conditions are held constant. Refused with the reason: a distributed mesh, terms on
another unknown, a condition that reads the last φ or values gathered per cell (wall functions), and a gradient that something else refreshes.
"""
residual_transpose(e) = throw(ArgumentError("equation $(e.name): the derivative of its residual is not its matrix (explicit terms or a " *
    "non-linear equation) and needs a reverse pass: `using Enzyme`"))

"""
    CellSum(f)
    PatchSum(patch, f)

A result of a flow for [`adjoint_gradient`](@ref): the sum of `f(fields, cell, p)` over the cells, or of `f(fields, face, p)` over the faces
of `patch`. `fields.U`, `fields.p`, `fields.nutf`, ... are the values there of any field of the region by its name: of a cell field in the cell, or in
the cell beside the face; of a face field on the face. `cell` has a `centre` and a `volume`; `face` a `centre`, `normal`, `area` and `delta`.
The value of the result is `objective(sim, p)`.

# Example
    drag = PatchSum(:wall, (w, face, p) -> w.pf*face.normal[1]*face.area)
"""
struct CellSum{F}
    f::F
end
"""
    PatchSum(patch, f)

The sum of `f(fields, face, p)` over the faces of `patch`: see [`CellSum`](@ref).
"""
struct PatchSum{F}
    patch::Symbol
    f::F
end
# the fields of a region on the host, copied from a device once each, and their values at a cell and a face beside it
struct HostFields{R,M}
    region::R
    geometry::M
    fields::Dict{Symbol,AbstractField}
end
HostFields(r) = HostFields(r, adapt(CPU(), region_mesh(r)), Dict{Symbol,AbstractField}())
struct FieldsAt{H,I,J}
    host::H
    cell::I
    face::J
end
function Base.getproperty(w::FieldsAt, name::Symbol)
    (; region, fields) = getfield(w, :host)
    φ = get!(fields, name) do
        φ = lookup(region, name)
        isnothing(φ) && throw(ArgumentError("the objective reads `$name`, no field of the region"))
        adapt(CPU(), _made_now(φ))
    end
    φ isa ConstantScalar && return φ.values
    at = φ isa Union{FaceScalarField,FaceVectorField} || φ isa Formula && !_in_cells(φ) ? getfield(w, :face) : getfield(w, :cell)
    isnothing(at) && throw(ArgumentError("the objective reads the face field `$name` in a cell"))
    φ[at]
end
_made_now(φ) = refresh!(φ)
_made_now(φ::Formula) = (foreach(_made_now, φ.fields); φ)
# the places of the sum, (cell, value) each
contributions((; f)::CellSum, h, p) = ((i, f(FieldsAt(h, i, nothing), h.geometry.cells[i], p)) for i ∈ eachindex(h.geometry.cells))
function contributions((; patch, f)::PatchSum, h, p)
    (; faces, boundary_cellsID, boundaries) = h.geometry
    b = findfirst(b -> b.name === patch, boundaries)
    isnothing(b) && throw(ArgumentError("PatchSum: the mesh has no patch :$patch"))
    ((boundary_cellsID[i], f(FieldsAt(h, boundary_cellsID[i], i), faces[i], p)) for i ∈ boundaries[b].IDs_range)
end
(objective::Union{CellSum,PatchSum})(sim, p) = sum(last, contributions(objective, HostFields(only(values(sim.regions))), p))

"""
    adjoint_gradient(case, objective, p; passes=1000)
    adjoint_gradient(case, objective::Union{CellSum,PatchSum}, p)

The gradient with respect to the parameters `p` (a vector) of `J = Σ_cells objective(φ, cell, p)`, φ being the solution
of the steady equation of the simulation `case(p)`, by the discrete adjoint: one run, one solve with the transposed
matrix, `Aᵀλ = ∂J/∂φ`, and one residual per few parameters, `dJ/dp = ∂J/∂p - λᵀ ∂R/∂p`. Needs `using ForwardDiff`.

`case(p)` returns a `Simulation` that has not run, made with `value_type=eltype(p)`, `output=nothing` and solver
tolerances as tight as the gradient has to be. `objective` is a function of numbers: `cell` has a `centre` and a
`volume`. The equation must be the only one of the case, steady, with coefficients that
do not depend on φ. Where it has explicit terms, a correction read from the last φ (a `Corrected()` Laplacian on a
non-orthogonal mesh, a deferred convection scheme), the adjoint is solved in at most `passes` passes, about as many as the
run takes, with [`residual_transpose`](@ref): add `using Enzyme`. A run that has not converged is refused with an
error. Its boundary conditions must fix the level of φ: the `reference` of a `solve!` is not seen.

With a [`CellSum`](@ref) or a [`PatchSum`](@ref) the case is any steady one of one region on one process: a flow with `SIMPLE`, `SIMPLEC`,
`CSIMPLE` or `CSIMPLEC`, its turbulence, wall functions and energy, or several equations of your own. The run converges first (its `time` has
`stop_when=Converged(...)`), then the derivative of one of its passes, each linear solve replaced by one sweep with the same
fixed point, is taken with dual numbers for groups of cells that do not see each other, and its transposed system is solved. The cost does not
grow with the number of parameters. The LU factorisation of that system sets the size of the mesh: 2 GiB for a turbulent flow on 10⁴ cells in 2D, more in 3D. Where
it does not fit in the free memory the system is solved by iterations, which is much slower.
"""
adjoint_gradient(args...; kw...) = throw(ArgumentError(
    "adjoint_gradient(case, objective, p) needs ForwardDiff.jl (`using ForwardDiff`) and a vector of parameters `p`"))

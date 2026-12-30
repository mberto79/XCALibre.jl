export SolverSetup, Schemes
export implicit_relaxation!, implicit_relaxation_diagdom!, setReference!
export solve_system!
export wrap_eqn, PETSC_OPTIONS, SOLVER_REGION
export is_report_rank
export global_any, global_sum, global_sum!, global_min, global_max, n_owned_cells, owned, gather, global_cell_index

struct SolverSetup{S1<:Union{Nothing,AbstractLinearSolver},S2<:Union{Nothing,AbstractSmoother},PT<:Union{Nothing,PreconditionerType},F<:Real,
        A<:Union{Nothing,Real},PR<:AbstractSolvePrecision}
    solver::S1 # nothing until bound: that of the equation
    smoother::S2
    preconditioner::PT # nothing until bound: that of the equation
    relax::F
    itmax::Int
    atol::A # nothing until bound: that of the float type
    rtol::F
    precision::PR
end

"""
    SolverSetup(; solver=nothing, preconditioner=nothing, relax=1.0, rtol=0.1, atol=eps(T)^0.9, itmax=1000, smoother=nothing,
        precision=FullPrecision())

The settings of the linear solve of one field, given by name in `Configuration(solvers=(p=SolverSetup(...), ...))`.

- `solver`: `Cg()`, `Cgs()`, `Bicgstab()`, `Gmres()` (restarted every 30 iterations) or, with `AMG` only, `Richardson()`. By
  default `Cg()` for a symmetric equation (diffusion only) and `Bicgstab()` for any other.
- `preconditioner`: `Jacobi()`, `DILU()`, `AMG(...)`, `BoomerAMG()`, ... By default `AMG()` for an elliptic equation (diffusion with no
  time derivative, as the pressure of an incompressible flow) and `Jacobi()` for any other. Where one is not available (e.g.
  `DILU` on a distributed mesh) a named substitute runs with a one-time warning; see the numerical setup page.
- `relax`: the relaxation factor of an outer iteration, 1 for none.
- `rtol`, `atol`, `itmax`: every solver, preconditioner, precision and backend stops when
  ‖D⁻¹(b - Ax)‖₂ ≤ `atol` + `rtol`·‖D⁻¹(b - Ax₀)‖₂, D = |diag(A)|, or after `itmax` iterations: the size of a Jacobi correction, `atol`
  in the units of the field (default: from the float type of the mesh) and `rtol` relative to that of the current field, not to ‖b‖.
- `smoother`: a smoother applied before the solve, `JacobiSmoother(...)`.
- `precision`: `FullPrecision()`, [`MixedF32`](@ref)`()` or [`MixedF16`](@ref)`()`.
"""
function SolverSetup(; solver=nothing, smoother=nothing, preconditioner=nothing, relax=1.0, itmax::Integer=1000, atol=nothing,
        rtol=0.1, precision=FullPrecision(), kwargs...)
    for (old, new) ∈ (:convergence => "give the residuals at which a run stops to its time, `Steady(iterations=n, stop_when=Converged(1e-7))`",
            :limit => "give `p_limits=(min, max)` to the algorithm, `CSIMPLE(p_limits=...)`, or `T_limits` to the energy model",
            :float_type => "the mesh sets the float type of the solve")
        haskey(kwargs, old) && throw(Removed08("SolverSetup($old=...)", new))
    end
    isempty(kwargs) || throw(ArgumentError("SolverSetup has no keyword $(join(keys(kwargs), ", "))"))
    solver, preconditioner = _deprecated_amg_solver(solver, preconditioner)
    relax, rtol = promote(float(relax), float(rtol))
    complete = !isnothing(solver) && !isnothing(preconditioner)
    complete && (preconditioner = _resolve_amg(preconditioner, solver, precision))
    setup = SolverSetup(solver, smoother, preconditioner, relax, Int(itmax), atol, rtol, precision)
    complete ? _check_any_path(setup) : setup
end

# the settings as an equation takes them: a solver and preconditioner for its matrix, the numbers in the float type `T` of its mesh
function bound_setup(s::SolverSetup, T; symmetric::Bool, elliptic::Bool)
    solver = something(s.solver, symmetric ? Cg() : Bicgstab())
    preconditioner = something(s.preconditioner, elliptic && _takes_amg(solver, s.precision) ? AMG() : Jacobi())
    s = SolverSetup(; solver, preconditioner=_for_solver(preconditioner, solver), s.smoother, s.relax, s.itmax, s.atol, s.rtol, s.precision)
    SolverSetup(s.solver, s.smoother, s.preconditioner, T(s.relax), s.itmax, T(something(s.atol, eps(T)^0.9)), T(s.rtol), s.precision)
end
bound_setup(::Nothing, T; kw...) = nothing
_for_solver(preconditioner, solver) = preconditioner

# equation workspace honouring the setup's precision; checks the serial path (see PRECONDITIONER_PATHS)
_workspace(setup::SolverSetup, eqn, dir...) =
    _workspace(setup.precision, _check_serial(setup), eqn, _b(eqn, dir...))
_workspace(::FullPrecision, setup, eqn, b) = _workspace(setup.solver, b, _index_type(_A(eqn)))
# serial meshes only: distributed mixed-precision solves go through PETSc and its preconditioners
function _workspace(precision::AbstractMixedPrecision, setup, eqn, b)
    precision isa MixedF16 && !(setup.preconditioner isa Jacobi) && throw(ArgumentError(
        "MixedF16 supports the Jacobi preconditioner only; use MixedF32 for $(nameof(typeof(setup.preconditioner)))"))
    MixedWorkspace(precision, setup.solver, setup.preconditioner, _A(eqn), b, eqn.equation.diag_nz)
end

# the preconditioner of a SolverSetup: built on the equation's matrix in full precision, inert
# under mixed precision, whose workspace builds its own
set_preconditioner(setup::SolverSetup, eqn, args...; kw...) = _set_preconditioner(setup.precision, setup, eqn, args...; kw...)
_set_preconditioner(::FullPrecision, setup, eqn, args...; kw...) = set_preconditioner(setup.preconditioner, eqn, args...; kw...)
_set_preconditioner(::AbstractMixedPrecision, setup, eqn; kw...) = _inert_preconditioner()

"""
    Schemes(; divergence=Linear(), laplacian=Corrected(), gradient=Gauss(), limiter=NoLimiter(), interpolation=Linear())

The discretisation schemes of one field, given per field name in `Configuration(schemes=(U=Schemes(...), ...))`.

# Inputs

- `divergence`: convection scheme, a `ConvectionScheme` such as `Upwind()`, `LUST()` or `Bounded(Upwind())`
- `laplacian`: Laplacian scheme, `Corrected()` or `Orthogonal()`
- `gradient`: gradient scheme, `Gauss()`, `LeastSquares()`, `Midpoint()` or `LsqMidpoint()`
- `limiter`: gradient limiter, `NoLimiter()`, `CellBased()`, `Venkatakrishnan(K)`, `FaceBased()` or `MFaceBased()`
- `interpolation`: of the field to the faces where no convection scheme is asked, as for the flux of the velocity: `Linear()` or, on meshes with skewed
  faces such as tetrahedra, `SkewCorrected()`, best with `gradient=LsqMidpoint()` or `Midpoint()`

What is left out is what the algorithm or model that solves the field takes by default (van Leer for the fraction of `VOF`), else the values above.
"""
struct Schemes{D<:ConvectionScheme,L<:DiffusionScheme,G<:GradientScheme,Lim<:GradientLimiter,I<:ConvectionScheme}
    divergence::D
    laplacian::L
    gradient::G
    limiter::Lim
    interpolation::I
    given::NTuple{5,Bool} # which of them were
end
function Schemes(; time=nothing, kw...)
    time === nothing || throw(Removed08("Schemes(time=...)", "give one time scheme to the run, `Simulation(model, config; time=Transient(scheme; dt, end_time))`"))
    s = _schemes(; kw...)
    Schemes(_scheme(s.divergence), _laplacian_scheme(s.laplacian), _scheme(s.gradient), _scheme(s.limiter), _interpolation_scheme(s.interpolation), map(n -> haskey(kw, n), keys(s)))
end
_schemes(; divergence=Linear(), laplacian=Corrected(), gradient=Gauss(), limiter=NoLimiter(), interpolation=Linear()) = (; divergence, laplacian, gradient, limiter, interpolation)
# those of `s`, with those of `default` where it leaves one out
filled(s::Schemes, default::Schemes) = Schemes(map((g, a, b) -> g ? a : b, s.given, _all(s), _all(default))...,
    map(|, s.given, default.given))
filled(s::Schemes, ::Nothing) = s
_all(s) = (s.divergence, s.laplacian, s.gradient, s.limiter, s.interpolation)

_scheme(s::AbstractScheme) = s
_scheme(::Type{S}) where S<:AbstractScheme = throw(Removed08("the scheme type $(nameof(S)) in Schemes", "give the instance, $(nameof(S))()"))
_scheme(::Nothing) = throw(Removed08("Schemes(limiter=nothing)", "give `limiter=NoLimiter()`, the default"))
_laplacian_scheme(::Union{Linear,Type{Linear}}) = throw(Removed08("Schemes(laplacian=Linear)", "give `laplacian=Corrected()` (the default) or `Orthogonal()`"))
_laplacian_scheme(s) = _scheme(s)
_interpolation_scheme(s) = s isa ConvectionScheme && !upwind_biased(s) ? s : throw(ArgumentError("Schemes(interpolation=$s): the values at the faces are taken by `Linear()` or `SkewCorrected()`"))


# (initial, final residual, iterations, converged); both residuals in the outer normalisation, the
# initial one of x₀ independent of the solve; `fresh=false`: the matrix is that of the last solve; `renew=false`: the
# preconditioner is kept although the matrix may have changed
function solve_system!(mesh, phiEqn::ModelEquation, setup, result, component; fresh=true, renew=fresh)
    res = residual(phiEqn, component)
    iterations, converged = _solve_system!(_solve_path(setup), mesh, phiEqn, setup, result, component; fresh, renew)
    res, residual(phiEqn, component), iterations, converged
end

"""
    solve_from_zero!(mesh, eqn, setup, φ, component; fresh=true)

Solves the assembled system of `eqn` for `φ` from zero with its right-hand side as it is, and returns the iterations and
whether it converged; no residual is taken. `fresh=false`: the matrix is that of the last solve, whose preconditioner is kept.
"""
function solve_from_zero!(mesh, eqn::ModelEquation, setup, φ, component; fresh=true)
    fill!(φ.values, 0)
    copyto!(eqn.equation.R, _b(eqn, component)) # b - A x₀, as `residual` leaves it
    _solve_system!(_solve_path(setup), mesh, eqn, setup, φ, component; fresh)
end

# AMG owns the outer iteration in every precision (AMG/9_AMG_update.jl); otherwise the precision picks the path
_solve_path(setup) = setup.precision

function _solve_system!(::FullPrecision, mesh, phiEqn, setup, result, component; kw...)
    (; preconditioner, solver) = phiEqn
    (; values) = result
    A = _A(phiEqn)
    _smooth!(setup.smoother, phiEqn, values, component)
    (; R, Fx, diag_nz) = phiEqn.equation
    _scale_rows!(Fx, R, _nzval(A), diag_nz, Val(true))
    scale = (; nzval=_nzval(A), dptr=diag_nz, tmp=_like_workspace(solver.x, Fx))
    iterations, converged = _krylov!(solver, A, R, values, Fx, preconditioner, scale, setup, _norm(Fx))
    converged || _warn_unconverged(phiEqn, setup, component, solver.stats.status, iterations, values)
    return iterations, converged
end

# R = b - A x₀ comes from `residual`; a smoother moves x₀ first
_smooth!(::Nothing, eqn, x0, component) = nothing
function _smooth!(smoother, eqn, x0, component)
    (; A, R, Fx, diag_nz) = eqn.equation
    b = _b(eqn, component)
    apply_smoother!(smoother, x0, A, b, diag_nz)
    launch!(_scaled_residual!, length(R), R, Fx, _rowptr(A), _colval(A), _nzval(A), diag_nz, x0, b)
end

# (iterations, converged) of A x = b from x₀ = values, which take the solution: A d = R from zero, then x₀ + d. R = b - A x₀;
# S = D⁻¹R, of norm r0, is the shadow vector and then scratch
function _krylov!(solver, A, R, values, S, precon, scale, setup, r0)
    (; itmax) = setup
    atol, rtol = map(eltype(values), (setup.atol, setup.rtol)) # tolerances may come in another precision
    (; x) = solver
    r0 ≤ _stop_target(atol, rtol, r0) && return 0, true
    r, s = _like_workspace(x, R), _like_workspace(x, S)
    kw = (; _stop_kwargs(solver, precon, scale, atol, rtol, r0)..., itmax=itmax, history=false)
    krylov_solve!(solver, A, r; _shadow(solver, s)..., kw...)
    iterations = Krylov.iteration_count(solver)
    if _broke_down(solver, itmax)
        krylov_solve!(solver, A, r; c=_fallback_shadow!(s), kw...)
        iterations += Krylov.iteration_count(solver)
    end

    if _broke_down(solver, itmax)
        @warn "$(nameof(typeof(solver))) broke down twice; the field keeps its previous values" maxlog=10
    else
        launch!(_add_correction!, length(values), values, x, one(eltype(values)))
    end

    iterations, _krylov_converged(solver)
end

function _solve_system!(::AbstractMixedPrecision, mesh, phiEqn, setup, result, component; kw...)
    (; values) = result
    A = _A(phiEqn)
    b = _b(phiEqn, component)
    apply_smoother!(setup.smoother, values, A, b, phiEqn.equation.diag_nz)
    iterations, converged, reason = mixed_solve!(phiEqn.solver, A, b, values, setup, mesh)
    converged || _warn_unconverged(phiEqn, setup, component, reason, iterations, values)
    return iterations, converged
end

# NEW SECTION: reporting linear solves that stop without meeting atol/rtol

# one message on every solve path (serial, mixed precision, AMG, PETSc), at most `maxlog` per equation
const UNCONVERGED_MAXLOG = 10

_solve_name(setup, tag) = string(nameof(typeof(setup.solver)),
    setup.precision isa FullPrecision ? "" : " ($(nameof(typeof(setup.precision))))",
    " solve", isempty(tag) ? "" : " [$tag]")

function _warn_unconverged(name, reason, iterations, rnorm, norm_name, setup, id)
    @warn "$name did not converge in $iterations iterations ($reason): $norm_name = " *
        "$(Float64(rnorm)), atol = $(setup.atol), rtol = $(setup.rtol) (shown at most " *
        "$UNCONVERGED_MAXLOG times per equation)" maxlog=UNCONVERGED_MAXLOG _id=id
end

# serial solves report ‖D⁻¹(b - Ax)‖₂ of the returned iterate, formed in the scratch array R
function _warn_unconverged(eqn::ModelEquation, setup, component, reason, iterations, values)
    (; A, R, diag_nz) = eqn.equation
    launch!(_initial_residual!, length(R), R, _rowptr(A), _colval(A), _nzval(A), diag_nz,
        values, _b(eqn, component))
    tag = _component_tag(component)
    _warn_unconverged(_solve_name(setup, tag), reason, iterations, norm(R),
        "‖D⁻¹(b - Ax)‖₂", setup, (:unconverged_solve, objectid(get_phi(eqn)), tag))
end

_component_tag(::Nothing) = ""
_component_tag(d::Direction) = "$("xyz"[d.value]) component"

# the shadow vector D⁻¹(b - Ax₀) is Krylov.jl's initial residual under M = D⁻¹, as in PETSc
_shadow(solver, s) = (;)
_shadow(::_ShadowWorkspace, s) = (; c=s)

@kernel function _initial_residual!(
        R, @Const(rowptr), @Const(colval), @Const(nzval), @Const(dptr), @Const(x), @Const(b))
    i = @index(Global)
    Ax = zero(eltype(R))
    @inbounds for nzi ∈ rowptr[i]:(rowptr[i + 1] - 1)
        Ax += nzval[nzi]*x[colval[nzi]]
    end
    @inbounds R[i] = (b[i] - Ax)/abs(nzval[dptr[i]])
end

## IMPLICIT RELAXATION KERNEL 

# Prepare variables for kernel and call
function implicit_relaxation!(
    phiEqn::E, field, alpha, component) where E<:ModelEquation
    # Extract sparse matrix properties and values
    A = _A(phiEqn)
    b = _b(phiEqn, component)
    colval = _colval(A)
    rowptr = _rowptr(A)
    nzval = _nzval(A)
    diag_nz = phiEqn.equation.diag_nz

    launch!(_relax_diagonal!, length(b), colval, rowptr, nzval, diag_nz, b, field, alpha)
end

@kernel function _relax_diagonal!(colval, rowptr, nzval, diag_nz, b, field, alpha)
    i = @index(Global)
    
    @inbounds begin
        nIndex = diag_nz[i]
        nzval[nIndex] /= alpha
        b[i] += (one(alpha) - alpha)*nzval[nIndex]*field[i]
    end
end


## IMPLICIT RELAXATION KERNEL with DIAGONAL DOMINANCE

# Prepare variables for kernel and call
function implicit_relaxation_diagdom!(
    phiEqn::E, field, alpha, component) where E<:ModelEquation
    # Extract sparse matrix properties and values
    A = _A(phiEqn)
    b = _b(phiEqn, component)
    colval = _colval(A)
    rowptr = _rowptr(A)
    nzval = _nzval(A)
    diag_nz = phiEqn.equation.diag_nz

    launch!(_implicit_relaxation_diagdom!, length(b), colval, rowptr, nzval, diag_nz, b, field, alpha)
end

@kernel function _implicit_relaxation_diagdom!(colval, rowptr, nzval, diag_nz, b, field, alpha)
    i = @index(Global)
    
    sumv = zero(eltype(b))

    @inbounds begin

        cIndex = diag_nz[i]

        start_index = rowptr[i]
        end_index = rowptr[i+1] -1
        for nzi ∈ start_index:end_index
            sumv += abs(nzval[nzi])
        end
        sumv -= abs(nzval[cIndex]) # remove diagonal contribution

        # Run implicit relaxation calculations
        D0 = nzval[cIndex]
        # by value: continuity makes the two equal, and a dual number would choose by its derivatives
        D_max = (plain(sumv) > plain(abs(D0)) ? sumv : abs(D0))/alpha
        nzval[cIndex] = D_max
        b[i] += (D_max - D0)*field[i]
    end
end


function setReference!(pEqn::E, pRef, cellID) where E<:ModelEquation
    if pRef === nothing
        return nothing
    else
        (; b, A, diag_nz) = pEqn.equation
        launch!(_setReference!, 1, _nzval(A), diag_nz, b, pRef, cellID)
    end
end

@kernel function _setReference!(nzval, diag_nz, b, pRef, cellID)
    i = @index(Global)

    @inbounds begin
        cIndex = diag_nz[cellID]
        b[cellID] += nzval[cIndex]*pRef
        nzval[cIndex] += nzval[cIndex]
    end
end

# φ shifted so that it takes the value `ref` in cell `cellID`, an original global cell id; nothing without `ref`
anchor!(mesh, φ, ::Nothing, cellID=1) = nothing
anchor!(mesh, φ, ref, cellID=1) = (v = φ.values; v .+= convert(eltype(v), ref) - cell_value(mesh, v, cellID); nothing)
cell_value(mesh, v, cellID) = sum(view(v, cellID:cellID))

function residual(eqn, component)
    (; A, R, Fx, diag_nz) = eqn.equation
    b = _b(eqn, component)
    values = get_values(get_phi(eqn), component)

    rowptr = _rowptr(A)
    colval = _colval(A)
    nzval = _nzval(A)
    launch!(_scaled_residual!, length(values), R, Fx, rowptr, colval, nzval, diag_nz, values, b)

    return _scaled_residual(sum2(abs, identity, R, Fx)...)
end

_scaled_residual(num, den) = num / ifelse(den > eps(den), den, one(den))

@kernel function _scaled_residual!(
        R, Fx, @Const(rowptr), @Const(colval), @Const(nzval), @Const(dptr), @Const(values), @Const(b))
    i = @index(Global)
    Ax = zero(eltype(R))
    @inbounds for nzi ∈ rowptr[i]:(rowptr[i + 1] - 1)
        Ax += nzval[nzi]*values[colval[nzi]]
    end

    @inbounds begin
        R[i] = b[i] - Ax
        Fx[i] = abs(nzval[dptr[i]]*values[i])
    end
end


# linear-solve seam: an Equation solves through solve_system! on its wrapped eqn. Serial = identity;
# Distribute overrides for DistributedMesh (DistributedEqn + PETScSolver). Extra kwargs (petsc_options)
# are ignored serially.
wrap_eqn(eqn, mesh, setup; kwargs...) = eqn

# the case's petsc_options (a String, or a NamedTuple by equation name), set while a simulation binds its equations
const PETSC_OPTIONS = ScopedValue{Any}("")
# the region whose equations are being bound: two regions may solve equations of one name
const SOLVER_REGION = ScopedValue(:main)


# true where solver progress/@info should print: always serial, only rank 0 when distributed
@inline is_report_rank(mesh) = true

# true on every rank if flag is true on any rank: serial identity, Distribute reduces over ranks
global_any(flag::Bool, mesh) = flag

# sum over ranks of a number or array (e.g. a patch integral): serial identity, Distribute reduces
global_sum(v, mesh) = v
# ‖v‖₂ over all ranks, `v` the owned part of an array
global_norm(v, mesh) = sqrt(global_sum(dot(v, v), mesh))
global_sum!(v, mesh) = v # an array of the backend, in place

# minimum and maximum over ranks (e.g. a global time step): serial identity, Distribute reduces
global_min(v, mesh) = v
global_max(v, mesh) = v

"""
    owned(mesh, φ)
    owned(region, φ)

The owned cells of `φ` (a cell scalar field or array) as a view: every cell in a serial run, the cells of this rank on
a distributed mesh. A broadcast into it changes no ghost cell; follow it with `exchange!(region, φ)`.
"""
owned(mesh::AbstractMesh, v::AbstractVector) = view(v, 1:n_owned_cells(mesh))
owned(mesh::AbstractMesh, φ::ScalarField) = owned(mesh, φ.values)

"""
    gather(v, mesh)

The owned entries of the cell array `v` on the host, in the cell order of the undecomposed mesh, on rank 0 (`nothing`
on the other ranks). Collective on a distributed mesh.
"""
gather(v::AbstractVector, mesh) = Array(owned(mesh, v))


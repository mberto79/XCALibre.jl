export SolverSetup, Runtime, Schemes, Adaptive
export implicit_relaxation!, implicit_relaxation_diagdom!, setReference!
export solve_system!
export wrap_eqn, PETSC_OPTIONS, SOLVER_REGION
export is_report_rank
export global_any, global_sum, global_sum!, global_min, global_max, n_owned_cells, owned, gather, global_cell_index
export LocalTimeStepping

# time-stepping modes passed as `Runtime(dt=...)`; a number is a fixed time step.
# A mode gives its first time step with initial_time_step(mode) (default: field `initial`).
abstract type AbstractTimeStepping end

initial_time_step(mode::AbstractTimeStepping) = mode.initial

struct SolverSetup{
    F<:Real,
    I<:Integer,
    S1<:AbstractLinearSolver,
    S2<:Union{Nothing, AbstractSmoother},
    PT<:PreconditionerType,
    PR<:AbstractSolvePrecision
    }
    solver::S1
    smoother::S2
    preconditioner::PT
    convergence::F
    relax::F
    limit::Union{Nothing, Tuple{F,F}}
    itmax::I
    atol::F
    rtol::F
    precision::PR
end

"""
    SolverSetup(; 
            # required keyword arguments 

            solver::S, 
            preconditioner::PT, 
            convergence, 
            relax,

            # optional keyword arguments

            float_type=Float64,
            smoother=nothing,
            limit=nothing,
            itmax::Integer=1000, 
            atol=(eps(float_type))^0.9,
            rtol=float_type(1e-1),
            precision=FullPrecision()

        ) where {S,PT<:PreconditionerType} = begin

            return SolverSetup(kwargs...)  
    end

This function is used to provide solver settings that will be used internally in XCALibre.jl. It returns a `SolverSetup` object with solver settings that are used internally by the flow solvers. 

# Input arguments

- `solver`: the outer iteration, one of `Cg()`, `Cgs()`, `Bicgstab()`, `Gmres()` (Krylov.jl, re-exported in XCALibre.jl) or `Richardson()` (with `AMG` only). `Gmres()` restarts every 30 iterations.
- `preconditioner`: the method, e.g. `Jacobi()`, `DILU()`, `AMG(coarsening=SmoothAggregation())`, `BoomerAMG()`. Where a preconditioner is not available (e.g. `DILU` on a distributed mesh) a named substitute runs with a one-time warning; see the preconditioners section of the numerical setup page
- `convergence`: residual target for this field that stops the outer (e.g. SIMPLE) iteration; it does not control the linear solver, which stops on `atol`, `rtol` and `itmax`. The residual, `Σ|b - Ax| / Σ|Aᵢᵢxᵢ|`, is taken on the field before the linear solve, so it does not depend on the solver settings.
- `relax`: specifies the relaxation factor to be used e.g. set to 1 for no relaxation
- `smoother`: specifies smoothing method to be applied before discretisation. `JacobiSmoother`: is currently the only choice (defaults to `nothing`)
- `limit`: used in some solvers to bound the solution within these limits e.g. (min, max). It defaults to `nothing`
- `itmax`: maximum number of iterations in a single solver pass (defaults to 1000). Also applies to PETSc solves.
- `atol`: absolute tolerance of the linear solve, in the field's units (defaults to eps(float_type)^0.9).
- `rtol`: relative tolerance of the linear solve (defaults to 1e-1). Every solver, preconditioner, precision and backend (including AMG and PETSc) stops when ‖D⁻¹(b - Ax)‖₂ ≤ `atol` + `rtol`·‖D⁻¹(b - Ax₀)‖₂, D = |diag(A)|: the size of a Jacobi correction, with `rtol` relative to that of the initial guess x₀ (the current field values), not to ‖b‖.
- `float_type`: specifies the floating point type to be used by the solver. It is also used to estimate the absolute tolerance for the solver (defaults to `Float64`)
- `precision`: precision of the linear solve, `FullPrecision()` (default), [`MixedF32`](@ref)`()` or [`MixedF16`](@ref)`()`.
"""
SolverSetup(;
        float_type=Float64,
        solver, 
        smoother::S2=nothing,
        preconditioner, 
        convergence, 
        relax, 
        limit=nothing,
        itmax::I=1000,
        atol=(eps(float_type))^0.9,
        rtol=1e-1 |> float_type,
        precision::PR=FullPrecision()
        ) where{S2,I,PR} = begin
        solver, preconditioner = _deprecated_amg_solver(solver, preconditioner)
        preconditioner = _resolve_amg(preconditioner, solver, precision)
        setup = SolverSetup{float_type,I,typeof(solver),S2,typeof(preconditioner),PR}(
            solver, smoother,preconditioner, 
            float_type(convergence), 
            float_type(relax), 
            limit,
            itmax, 
            float_type(atol),
            float_type(rtol),
            precision)
        _check_any_path(setup)
    end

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
    Adaptive(; initial, max_courant=0.75, max_alpha_courant=0.5, min_shrink=0.1, max_grow=1.2, tolerance=Inf)

A time step that follows the Courant number, from `initial`: each step aims at `max_courant` (and
`max_alpha_courant` across a multiphase interface), changing by a factor between `min_shrink` and `max_grow`.
`min_shrink` is not applied by an explicit algorithm (Godunov), whose step never exceeds its stability limit.

`tolerance`, with a multi-stage time scheme (`TRBDF2()`, `ESDIRK3()`, `ESDIRK4()`), also holds the estimated error of a step:
for each unknown with a time derivative its root mean square over that of the unknown, the largest of them. A step above the
tolerance is taken again with a smaller Δt. `max_courant=Inf` leaves the step to the error alone. The linear solves need
tolerances well below it.
"""
struct Adaptive{T,F<:Real} <: AbstractTimeStepping
    initial::T
    max_courant::F
    max_alpha_courant::F
    min_shrink::F
    max_grow::F
    tolerance::F
end
Adaptive(; initial, max_courant=0.75, max_alpha_courant=0.5, min_shrink=0.1, max_grow=1.2, tolerance=Inf) =
    Adaptive(float(initial), promote(max_courant, max_alpha_courant, min_shrink, max_grow, tolerance)...)

# The reduction rule is a singleton type, not a `Symbol`, so that `LocalTimeStepping` is `isbits`
# and can be passed to GPU kernels.
struct MinDt end
struct MeanDt end
struct MaxDt end

"""
    LocalTimeStepping(; max_courant=1.0, start_courant=max_courant, ramp=0, turbulence_dt=:min)

Local (per-cell) pseudo-time stepping for the explicit density-based solver
(`Godunov()`). Pass it to `Runtime` as `dt` to converge
steady problems faster: every cell advances with its own time step
`dt_i = CFL / (0.5 Σ_f (|U_i·n_f| + a_i) A_f / V_i + ν_eff Σ_f A_f² / V_i²)`, so the result of a
converged run does not depend on `dt` and the iterations are not a time history. It combines with
`FEuler()`, `RK2()` and the multistage schemes `RK3()`, `RK4()`, `RK5()`.

# Input arguments

- `max_courant::AbstractFloat`: Courant number of the cells (final value of the ramp).
- `start_courant::AbstractFloat`: Courant number of the first iteration.
- `ramp::Integer`: number of iterations over which the Courant number grows linearly from
  `start_courant` to `max_courant` (`0` = no ramp). Useful to start from a uniform field.
- `turbulence_dt::Symbol`: the implicit turbulence equations take one time step, the `:min` (default), `:mean` or `:max` of the cell time steps of the iteration.
"""
struct LocalTimeStepping{F<:Real,I<:Integer,R<:Union{MinDt,MeanDt,MaxDt}} <: AbstractTimeStepping
    max_courant::F
    start_courant::F
    ramp::I
    turbulence_dt::R
end

_turbulence_dt_rule(s::Symbol) = s === :min ? MinDt() : s === :mean ? MeanDt() : s === :max ? MaxDt() :
    throw(ArgumentError("`turbulence_dt` must be :min, :mean or :max, got :$s"))
_turbulence_dt_rule(r::Union{MinDt,MeanDt,MaxDt}) = r

function LocalTimeStepping(; max_courant=1.0, start_courant=max_courant, ramp=0, turbulence_dt=:min, kwargs...)
    for (old, new) in (:maxCo => :max_courant, :startCo => :start_courant)
        haskey(kwargs, old) && throw(Removed08("LocalTimeStepping($old=...)", "give `$new=...`, named as in `Adaptive`"))
    end
    isempty(kwargs) || throw(ArgumentError("LocalTimeStepping has no keyword $(join(keys(kwargs), ", "))"))
    LocalTimeStepping(float(max_courant), float(start_courant), Int(ramp), _turbulence_dt_rule(turbulence_dt))
end

# pseudo-time: every iteration sets dt from the cell steps before it is used
initial_time_step(::LocalTimeStepping) = InSI(1.0)

struct Runtime{I<:Integer,F,V<:AbstractVector{F}, A<:Union{Nothing, AbstractTimeStepping},C<:Union{Nothing,RunControl}}
    iterations::I
    dt::V
    write_interval::I
    mode::A
    control::C
end

"""
    Runtime(; iterations, dt=nothing, end_time=nothing, outer_loops=1, stop_at=nothing, stop_when=:default,
        report=Iterations(10))

How long and how a simulation runs, given to `Simulation(model, config; runtime=...)`.

- `iterations`: the number of iterations (steady) or time steps (transient).
- `dt`: the time step of a transient run: a number, `Adaptive(initial=..., max_courant=...)` to follow the
  Courant number, or `LocalTimeStepping(...)` for the density-based solver. A steady run takes none.
- `end_time`: transient runs stop at this time, or after `iterations` steps (if given) if that comes first.
- `outer_loops`: passes of the algorithm within one time step, with the old levels unchanged.
- `stop_at`: `WallTime(hours=...)` ends the run cleanly before a job limit.
- `stop_when`: `Converged()` (the default of steady runs), `Converged(monitor, column; window, rtol)` and
  `Below(monitor, column; tol)` on the series of a monitor, `Diverged(growth=1e3, window=50)` (opt-in), a
  tuple of them (stops when every `Converged` and `Below` is met, or any `Diverged`), or `nothing`.
  Transient runs do not stop on residuals unless asked.
- `report`: how often a progress line is written to `log.txt`, `Iterations(n)` or `TimeInterval(t)`.

A file named `STOP` in the working directory ends a run cleanly; a file named `WRITE` writes the fields
and continues. Ctrl-C ends the run at the end of the current iteration.

# Examples

```julia
runtime = Runtime(iterations=2000)                                          # steady
runtime = Runtime(iterations=1000, dt=1e-3)                                 # fixed time step
runtime = Runtime(iterations=1000, dt=Adaptive(initial=1e-4, max_courant=0.75), end_time=0.5)
```
"""
function Runtime(; iterations::Union{Integer,Nothing}=nothing, dt=nothing, write_interval=nothing, time_step=nothing, adaptive=nothing,
    outer_loops=1, end_time=nothing, stop_at=nothing, stop_when=:default, report=Iterations(10))
    isnothing(adaptive) || throw(ArgumentError(
        "`Runtime(adaptive=...)` was removed: give `dt=Adaptive(initial=..., max_courant=...)`"))
    time_step === nothing || throw(ArgumentError("`Runtime(time_step=...)` was removed: give `dt` (none for a steady run)"))
    write_interval === nothing || throw(ArgumentError("`Runtime(write_interval=n)` was removed: give " *
        "`Simulation(model, config; output=Output(every=Iterations(n)))`, or `output=nothing`"))
    outer_loops >= 1 || throw(ArgumentError("`outer_loops` must be at least 1, got $outer_loops"))
    iterations === nothing && end_time === nothing && throw(ArgumentError("give `iterations`, or `end_time` for a transient run"))
    iterations = something(iterations, typemax(Int))
    control = RunControl(Int(outer_loops), end_time, stop_at, _stop_when(stop_when), report)
    step = something(dt, InSI(1.0)) # a steady run counts iterations
    Runtime(iterations, [_first_dt(step)], typeof(iterations)(-1), _mode(step), control)
end

units(::Type{<:Runtime}) = (dt=SI.time,)
units(::Type{<:RunControl}) = (end_time=SI.time,)
units(::Type{<:Adaptive}) = (initial=SI.time,)

_stop_when(s::Union{Symbol,Nothing,Converged,Below,Diverged}) = s
_stop_when(s::Tuple) = (foreach(_stop_when, s); s)
_stop_when(s) = throw(ArgumentError("`stop_when` takes Converged(), Converged(monitor, column; ...), Below(...), " *
    "Diverged(...) or a tuple of them, got $s"))

_first_dt(dt::Number) = float(dt)
_first_dt(dt::InSI) = dt
_first_dt(mode::AbstractTimeStepping) = _first_dt(initial_time_step(mode))
_mode(::Union{Number,InSI}) = nothing
_mode(mode::AbstractTimeStepping) = mode

"""
    Schemes(; divergence=Linear(), laplacian=Corrected(), gradient=Gauss(), limiter=NoLimiter())

The discretisation schemes of one field, given per field name in `Configuration(schemes=(U=Schemes(...), ...))`.

# Inputs

- `divergence`: convection scheme, a `ConvectionScheme` such as `Upwind()`, `LUST()` or `Bounded(Upwind())`
- `laplacian`: Laplacian scheme, `Corrected()` or `Orthogonal()`
- `gradient`: gradient scheme, `Gauss()`, `LeastSquares()` or `Midpoint()`
- `limiter`: gradient limiter, `NoLimiter()`, `CellBased()`, `Venkatakrishnan(K)`, `FaceBased()` or `MFaceBased()`
"""
struct Schemes{D<:ConvectionScheme,L<:DiffusionScheme,G<:GradientScheme,Lim<:GradientLimiter}
    divergence::D
    laplacian::L
    gradient::G
    limiter::Lim
end
function Schemes(; time=nothing, divergence=Linear(), laplacian=Corrected(), gradient=Gauss(), limiter=NoLimiter())
    time === nothing || throw(Removed08("Schemes(time=...)", "give `Configuration(time=...)`, one time scheme for the case"))
    Schemes(_scheme(divergence), _laplacian_scheme(laplacian), _scheme(gradient), _scheme(limiter))
end

_scheme(s::AbstractScheme) = s
_scheme(::Type{S}) where S<:AbstractScheme = throw(Removed08("the scheme type $(nameof(S)) in Schemes", "give the instance, $(nameof(S))()"))
_scheme(::Nothing) = throw(Removed08("Schemes(limiter=nothing)", "give `limiter=NoLimiter()`, the default"))
_laplacian_scheme(::Union{Linear,Type{Linear}}) = throw(Removed08("Schemes(laplacian=Linear)", "give `laplacian=Corrected()` (the default) or `Orthogonal()`"))
_laplacian_scheme(s) = _scheme(s)


# (initial, final residual, iterations, converged); both residuals in the outer normalisation, the
# initial one of x₀ independent of the solve; `fresh=false`: the matrix is that of the last solve
function solve_system!(mesh, phiEqn::ModelEquation, setup, result, component; fresh=true)
    res = residual(phiEqn, component)
    iterations, converged = _solve_system!(_solve_path(setup), mesh, phiEqn, setup, result, component; fresh)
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

function _solve_system!(::FullPrecision, mesh, phiEqn, setup, result, component; fresh=true)

    precon = phiEqn.preconditioner
    solver = phiEqn.solver
    (; x) = solver
    (; values) = result
    
    A = _A(phiEqn)
    b = _b(phiEqn, component)

    r0 = _stop_norm!(setup.smoother, solver, phiEqn, values, b, x)

    # R and Fx are scratch once `residual` has summed them
    (; R, Fx, diag_nz) = phiEqn.equation
    scale = (; nzval=_nzval(A), dptr=diag_nz, tmp=_like_workspace(x, Fx))
    iterations, converged = _krylov!(solver, A, b, values, R, precon, scale, setup, r0)
    converged || _warn_unconverged(phiEqn, setup, component, solver.stats.status, iterations, values)
    return iterations, converged
end

# (iterations, converged) of A x = b from x₀ = values, which take the solution; R holds D⁻¹(b - A x₀) of norm r0
# (`nothing`: the solver takes the target from its own first residual)
function _krylov!(solver, A, b, values, R, precon, scale, setup, r0)
    (; itmax) = setup
    atol, rtol = map(eltype(values), (setup.atol, setup.rtol)) # tolerances may come in another precision
    (; x) = solver
    # x₀ already meets the target: Krylov.jl's iterate would be stale
    !isnothing(r0) && r0 ≤ _stop_target(atol, rtol, r0) && return 0, true
    bw, x0 = _like_workspace(x, b), _like_workspace(x, values)
    kw = (; _stop_kwargs(solver, precon, scale, atol, rtol, r0)..., itmax=itmax, history=false)
    krylov_solve!(solver, A, bw, x0; _shadow(solver, R, x)..., kw...)
    iterations = Krylov.iteration_count(solver)
    # values still hold x₀: re-solve from there with a dense shadow in R, whose shadow role is over
    if _broke_down(solver, itmax)
        krylov_solve!(solver, A, bw, x0; c=_fallback_shadow!(_like_workspace(x, R)), kw...)
        iterations += Krylov.iteration_count(solver)
    end

    if _broke_down(solver, itmax)
        @warn "$(nameof(typeof(solver))) broke down twice; the field keeps its previous values" maxlog=10
    else
        launch!(_copy!, length(values), values, x)
    end

    iterations, _krylov_converged(solver)
end

function _solve_system!(::AbstractMixedPrecision, mesh, phiEqn, setup, result, component; fresh=true)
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
_component_tag(::XDir) = "x component"
_component_tag(::YDir) = "y component"
_component_tag(::ZDir) = "z component"

# ‖D⁻¹(b - Ax₀)‖₂, leaving D⁻¹(b - Ax₀) in R for CG's target and BiCGStab's shadow; GMRES and CGS take it
# from their own first residual. Without a smoother R holds b - Ax₀ from `residual`, scaled in place
function _stop_norm!(::Nothing, ::Union{CgWorkspace,BicgstabWorkspace}, eqn, x0, b, x)
    (; A, R, diag_nz) = eqn.equation
    launch!(_jacobi_scale!, length(R), R, _nzval(A), diag_nz)
    _norm_R(R, x)
end
function _stop_norm!(smoother, solver::Union{CgWorkspace,BicgstabWorkspace}, eqn, x0, b, x)
    (; A, R, diag_nz) = eqn.equation
    apply_smoother!(smoother, x0, A, b, diag_nz)
    launch!(_initial_residual!, length(R), R, _rowptr(A), _colval(A), _nzval(A), diag_nz, x0, b)
    _norm_R(R, x)
end
_stop_norm!(smoother, solver, eqn, x0, b, x) =
    (apply_smoother!(smoother, x0, _A(eqn), b, eqn.equation.diag_nz); nothing)
_norm_R(R, x) = (r0 = _like_workspace(x, R); sqrt(Krylov.kdotr(length(R), r0, r0)))

@kernel function _jacobi_scale!(R, @Const(nzval), @Const(dptr))
    i = @index(Global)
    @inbounds R[i] = R[i]/abs(nzval[dptr[i]])
end

# BiCGStab shadow vector D⁻¹(b - Ax₀), Krylov.jl's initial residual under M = D⁻¹ (as PETSc bcgs with
# Jacobi): its default c = b suits only a zero initial guess, and warm-started iterates degraded as
# steady runs converged
_shadow(solver, R, x) = (;)
_shadow(::BicgstabWorkspace, R, x) = (; c=_like_workspace(x, R))

@kernel function _initial_residual!(
        R, @Const(rowptr), @Const(colval), @Const(nzval), @Const(dptr), @Const(x), @Const(b))
    i = @index(Global)
    Ax = zero(eltype(R))
    @inbounds for nzi ∈ rowptr[i]:(rowptr[i + 1] - 1)
        Ax += nzval[nzi]*x[colval[nzi]]
    end
    @inbounds R[i] = (b[i] - Ax)/abs(nzval[dptr[i]])
end

@kernel function _copy!(a, b)
    i = @index(Global)

    @inbounds begin
        a[i] = b[i]  
    end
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
        D_max = max(abs(D0), sumv)/alpha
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
    (; A, R, Fx) = eqn.equation
    b = _b(eqn, component)
    values = get_values(get_phi(eqn), component)

    rowptr = _rowptr(A)
    colval = _colval(A)
    nzval = _nzval(A)
    launch!(_scaled_residual!, length(values), R, Fx, rowptr, colval, nzval, values, b)

    return _scaled_residual(sum2(abs, identity, R, Fx)...)
end

_scaled_residual(num, den) = num / ifelse(den > eps(den), den, one(den))

@kernel function _scaled_residual!(R, Fx, @Const(rowptr), @Const(colval), @Const(nzval), @Const(values), @Const(b))
    i = @index(Global)
    Ax = zero(eltype(R))
    Dx = zero(eltype(R))
    xi = values[i]

    @inbounds for nzi ∈ rowptr[i]:(rowptr[i + 1] - 1)
        Aij = nzval[nzi]
        j = colval[nzi]
        Ax += Aij * values[j]
        if j == i
            Dx = Aij * xi
        end
    end

    @inbounds begin
        R[i] = b[i] - Ax
        Fx[i] = abs(Dx)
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


export SolverSetup, Runtime, Schemes
export explicit_relaxation!, implicit_relaxation!, implicit_relaxation_diagdom!, setReference!
export solve_system!
export sync!
export wrap_eqn
export unwrap_eqn
export is_distributed_mesh
export is_report_rank
export global_any, global_sum, global_min, n_owned_cells, global_cell_index
export solve_equation!
export AdaptiveTimeStepping, LocalTimeStepping

# time-stepping modes passed as `Runtime(time_step=...)`; a number is a fixed time step.
# A mode gives its first time step with initial_time_step(mode) (default: field `dt`).
abstract type AbstractTimeStepping end

initial_time_step(mode::AbstractTimeStepping) = mode.dt

struct SolverSetup{
    F<:AbstractFloat,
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
set_preconditioner(setup::SolverSetup, eqn, args...) = _set_preconditioner(setup.precision, setup, eqn, args...)
_set_preconditioner(::FullPrecision, setup, eqn, args...) = set_preconditioner(setup.preconditioner, eqn, args...)
_set_preconditioner(::AbstractMixedPrecision, setup, eqn) = _inert_preconditioner()
_set_preconditioner(::AbstractMixedPrecision, setup, eqn, BCs, config) =
    set_preconditioner(setup.preconditioner, eqn, BCs, config)

struct AdaptiveTimeStepping{F<:AbstractFloat} <: AbstractTimeStepping
    dt::F
    maxCo::F
    maxAlphaCo::F
    minShrink::F
    maxGrow::F
end
Adapt.@adapt_structure AdaptiveTimeStepping

"""
    AdaptiveTimeStepping(; 
        # keyword arguments

        dt,
        maxCo=0.75,
        maxAlphaCo=0.5,
        minShrink=0.1,
        maxGrow=1.2
    )

Constructs an `AdaptiveTimeStepping` object used to control automatic time-step adjustment
based on the Courant number.

Pass it to `Runtime` as `time_step` to enable adaptive time stepping in transient simulations.
A number passed as `time_step` instead gives a fixed time step.

# Input arguments

- `dt::AbstractFloat`: initial time step (required). On restart, the time step saved with the
  restart data is used instead.
- `maxCo::AbstractFloat`: target maximum Courant number. The time step will be adjusted
  such that the computed Courant number approaches this value.
- `maxAlphaCo::AbstractFloat`: target maximum Alpha Courant number. The time step will be adjusted
  such that the computed Courant number approaches this value.
- `minShrink::AbstractFloat`: lower bound on the multiplicative factor applied to the
  current time step. Prevents excessively large reductions in a single update. Not applied
  by the explicit density-based solver (`Fluid{SupersonicFlow}`), whose step never exceeds the CFL limit.
- `maxGrow::AbstractFloat`: upper bound on the multiplicative factor applied to the
  current time step. Prevents excessive time-step growth.
"""
AdaptiveTimeStepping(;
    dt,
    maxCo=0.75,
    maxAlphaCo=0.5,
    minShrink=0.1,
    maxGrow=1.2
) = AdaptiveTimeStepping(promote(float(dt), maxCo, maxAlphaCo, minShrink, maxGrow)...)

# The reduction rule is a singleton type, not a `Symbol`, so that `LocalTimeStepping` is `isbits`
# and can be passed to GPU kernels.
struct MinDt end
struct MeanDt end
struct MaxDt end

"""
    LocalTimeStepping(; maxCo=1.0, startCo=maxCo, ramp=0, turbulence_dt=:min)

Local (per-cell) pseudo-time stepping for the explicit density-based solver
(`Fluid{SupersonicFlow}`, `godunov!`). Pass it to `Runtime` as `time_step` to converge
steady problems faster: every cell advances with its own time step
`dt_i = CFL / (0.5 Σ_f (|U_i·n_f| + a_i) A_f / V_i + ν_eff Σ_f A_f² / V_i²)`, so the result of a
converged run does not depend on `dt` and the iterations are not a time history. It combines with
`FEuler()`, `RK2()` and the multistage schemes `RK3()`, `RK4()`, `RK5()`.

# Input arguments

- `maxCo::AbstractFloat`: Courant number of the cells (final value of the ramp).
- `startCo::AbstractFloat`: Courant number of the first iteration.
- `ramp::Integer`: number of iterations over which the Courant number grows linearly from
  `startCo` to `maxCo` (`0` = no ramp). Useful to start from a uniform field.
- `turbulence_dt::Symbol`: the implicit turbulence equations take one time step, the `:min` (default), `:mean` or `:max` of the cell time steps of the iteration.
"""
struct LocalTimeStepping{F<:AbstractFloat,I<:Integer,R<:Union{MinDt,MeanDt,MaxDt}} <: AbstractTimeStepping
    maxCo::F
    startCo::F
    ramp::I
    turbulence_dt::R
end
Adapt.@adapt_structure LocalTimeStepping

_turbulence_dt_rule(s::Symbol) = s === :min ? MinDt() : s === :mean ? MeanDt() : s === :max ? MaxDt() :
    throw(ArgumentError("`turbulence_dt` must be :min, :mean or :max, got :$s"))
_turbulence_dt_rule(r::Union{MinDt,MeanDt,MaxDt}) = r

function LocalTimeStepping(; maxCo=1.0, startCo=maxCo, ramp=0, turbulence_dt=:min)
    LocalTimeStepping(float(maxCo), float(startCo), Int(ramp), _turbulence_dt_rule(turbulence_dt))
end

# pseudo-time: every iteration sets dt from the cell steps before it is used
initial_time_step(::LocalTimeStepping) = 1.0

struct Runtime{I<:Integer,F<:AbstractFloat, V<:AbstractVector{F}, A<:Union{Nothing, AbstractTimeStepping}}
    iterations::I
    dt::V
    write_interval::I
    mode::A
end
Adapt.@adapt_structure Runtime

"""
    Runtime(; iterations::Integer, write_interval::Integer, time_step)

This is a convenience function to set the top-level runtime information. The inputs are all keyword arguments and provide basic information to flow solvers just before running a simulation.

# Input arguments

- `iterations::Integer`: specifies the number of iterations in a simulation run.
- `write_interval::Integer`: defines how often simulation results are written to file (on the current working directory). The interval is currently based on number of iterations. Set to `-1` to run without writing results to file.
- `time_step`: how the simulation advances in time:
  - an `Integer` for steady simulations, where it is simply an iteration counter (use `1`);
  - a number for a fixed time step in transient simulations;
  - `AdaptiveTimeStepping(dt=..., maxCo=...)` to adjust the time step from the Courant number in transient simulations;
  - `LocalTimeStepping(...)` for local pseudo-time stepping with the density-based solver (`Fluid{SupersonicFlow}`).

# Examples

```julia
runtime = Runtime(iterations=2000, time_step=1, write_interval=2000)       # steady
runtime = Runtime(iterations=1000, time_step=1e-3, write_interval=100)     # fixed time step
runtime = Runtime(iterations=1000, write_interval=100,
    time_step=AdaptiveTimeStepping(dt=1e-4, maxCo=0.75))                   # adaptive time step
```
"""
function Runtime(; iterations::I, write_interval::I, time_step, adaptive=nothing) where I<:Integer
    isnothing(adaptive) || throw(ArgumentError(
        "`Runtime(adaptive=...)` was removed: pass the mode as `time_step`, e.g. `time_step=AdaptiveTimeStepping(dt=1e-3, maxCo=0.5)`"))
    Runtime(iterations, [_first_dt(time_step)], write_interval, _mode(time_step))
end

_first_dt(dt::Real) = float(dt)
_first_dt(mode::AbstractTimeStepping) = float(initial_time_step(mode))
_mode(::Real) = nothing
_mode(mode::AbstractTimeStepping) = mode

# Set schemes function definition with default set variables
"""
    Schemes(;
        # keyword arguments and their default values
        time=SteadyState,
        divergence=Linear, 
        laplacian=Linear, 
        gradient=Gauss,
        limiter=nothing) = begin

        # Returns Schemes struct used to configure discretisation
        
        Schemes(
            time=time,
            divergence=divergence,
            laplacian=laplacian,
            gradient=gradient,
            limiter=limiter
        )   
    end

The `Schemes` struct is used at the top-level API to help users define discretisation schemes for every field solved.

# Inputs

- `time`: is used to set the time schemes (default is `SteadyState`)
- `divergence`: is used to set the divergence scheme (default is `Linear`) 
- `laplacian`: is used to set the laplacian scheme (default is `Linear`)
- `gradient`:  is used to set the gradient scheme (default is `Gauss`)
- `limiter`: is used to specify if gradient limiters should be used, currently supported limiters include `CellBased`, `Venkatakrishnan`, `FaceBased` and `MFaceBased` (default is `nothing`)
"""
@kwdef struct Schemes
    time=SteadyState
    divergence=Linear
    laplacian=Linear
    gradient=Gauss
    limiter=nothing
end


# eqn.model.terms[1].flux implies that the time term must always be defined first when constructing an equation.
function solve_equation!(
    eqn::ModelEquation{T,M,E,S,P}, phi, phiBCs, solversetup, config; rho_prev=eqn.model.terms[1].flux, time=nothing, ref=nothing, irelax=nothing
    ) where {T<:ScalarModel,M,E,S,P}

    discretise!(eqn, phi, config, rho_prev=rho_prev, time=time)
    apply_boundary_conditions!(eqn, phiBCs, nothing, time, config)
    if length(eqn.model.terms) == 1 && typeof(eqn.model.terms[1]) <: Laplacian
        make_symmetric!(eqn, config) # added this to test stability of periodic boundaries
    end
    setReference!(eqn, ref, 1, config)
    if !isnothing(irelax)
        implicit_relaxation!(eqn, phi.values, irelax, nothing, config)
        # implicit_relaxation_diagdom!(eqn, phi.values, irelax, nothing, config)
    end
    update_preconditioner!(eqn.preconditioner, phi.mesh, config)
    res = solve_system!(eqn, solversetup, phi, nothing, config)
    return res
end

# psiEqn.model.terms[1].flux implies that the time term must always be defined first when constructing an equation.
function solve_equation!(
    psiEqn::ModelEquation{T,M,E,S,P}, psi, psiBCs, solversetup, xdir, ydir, zdir, config; rho_prev=psiEqn.model.terms[1].flux, time=nothing
    ) where {T<:VectorModel,M,E,S,P}

    mesh = psi.mesh

    discretise!(psiEqn, psi, config, rho_prev=rho_prev, time=time)
    update_equation!(psiEqn, config)
    
    apply_boundary_conditions!(psiEqn, psiBCs, xdir, time, config)
    # implicit_relaxation!(psiEqn, psi.x.values, solversetup.relax, xdir, config)
    implicit_relaxation_diagdom!(psiEqn, psi.x.values, solversetup.relax, xdir, config)
    update_preconditioner!(psiEqn.preconditioner, mesh, config)
    resx = solve_system!(psiEqn, solversetup, psi.x, xdir, config)
    
    update_equation!(psiEqn, config)
    apply_boundary_conditions!(psiEqn, psiBCs, ydir, time, config)
    # implicit_relaxation!(psiEqn, psi.y.values, solversetup.relax, ydir, config)
    implicit_relaxation_diagdom!(psiEqn, psi.y.values, solversetup.relax, ydir, config)
    # update_preconditioner!(psiEqn.preconditioner, mesh, config)
    resy = solve_system!(psiEqn, solversetup, psi.y, ydir, config)
    
    # Z velocity calculations (3D Mesh only)
    resz = zero(_get_float(mesh))
    if typeof(mesh) <: Mesh3
        update_equation!(psiEqn, config)
        apply_boundary_conditions!(psiEqn, psiBCs, zdir, time, config)
        # implicit_relaxation!(psiEqn, psi.z.values, solversetup.relax, zdir, config)
        implicit_relaxation_diagdom!(psiEqn, psi.z.values, solversetup.relax, zdir, config)
        # update_preconditioner!(psiEqn.preconditioner, mesh, config)
        resz = solve_system!(psiEqn, solversetup, psi.z, zdir, config)
    end
    return resx, resy, resz
end

solve_system!(phiEqn::ModelEquation, setup, result, component, config) =
    _solve_system!(setup.precision, phiEqn, setup, result, component, config)

function _solve_system!(::FullPrecision, phiEqn, setup, result, component, config)

    (; itmax, atol, rtol) = setup
    precon = phiEqn.preconditioner
    solver = phiEqn.solver
    (; x) = solver
    
    (; hardware, runtime) = config
    (; backend, workgroup) = hardware
    (; values, mesh) = result
    
    A = _A(phiEqn)
    opA = A
    b = _b(phiEqn, component)

    res = residual(phiEqn, component, config) # outer residual of x₀: independent of the solve
    apply_smoother!(setup.smoother, values, A, b, hardware)

    (; R, Fx, diag_nz) = phiEqn.equation
    bw, x0 = _like_workspace(x, b), _like_workspace(x, values)
    r0 = _initial_residual_norm!(solver, phiEqn, values, b, x, config)
    # x₀ already meets the target: Krylov.jl's iterate would be stale
    if !isnothing(r0) && r0 ≤ _stop_target(atol, rtol, r0)
        # Gate G1: a solve that converged in zero iterations is still a solve, and
        # the monitor has to see it. Without this, a problem already sitting at its
        # exact solution records NOTHING, and `check_linear_convergence` cannot
        # tell "every solve converged" from "no solve ever ran" - it reports the
        # latter as a failure. `record_linear_solve!` recomputes the true residual
        # from A, values and b, so iterations=0 is the only thing it needs told.
        record_linear_solve!(phiEqn, setup, component, config, 0)
        return res
    end
    # R and Fx are scratch once `residual` has summed them
    scale = (; nzval=_nzval(A), dptr=diag_nz, tmp=_like_workspace(x, Fx))
    kw = (; _stop_kwargs(solver, precon, scale, atol, rtol, r0)..., itmax=itmax, history=false)
    krylov_solve!(solver, opA, bw, x0; _shadow(solver, phiEqn, x)..., kw...)
    # values still hold x₀: re-solve from there with a dense shadow in R, whose shadow role is over
    if _broke_down(solver, itmax)
        krylov_solve!(solver, opA, bw, x0; c=_fallback_shadow!(_like_workspace(x, R)), kw...)
    end

    if _broke_down(solver, itmax)
        @warn "$(nameof(typeof(solver))) broke down twice; the field keeps its previous values" maxlog=10
    else
        ndrange = length(values)
        kernel! = _sized(_copy!, backend, workgroup, ndrange)
        kernel!(values, x)
    end

    _krylov_converged(solver) || _warn_unconverged(phiEqn, setup, component,
        solver.stats.status, Krylov.iteration_count(solver), config)

    # Gate G1: hand the linear-solve statistics to the residual monitor.
    # Safe here even though `record_linear_solve!` borrows the equation's R/Fx
    # scratch: `res` above is computed from x0 BEFORE the solve, so it is
    # already a scalar and cannot be disturbed by this call.
    record_linear_solve!(phiEqn, setup, component, config,
                         Krylov.iteration_count(solver))
    return res
end

function _solve_system!(::AbstractMixedPrecision, phiEqn, setup, result, component, config)
    (; values) = result
    A = _A(phiEqn)
    b = _b(phiEqn, component)
    res = residual(phiEqn, component, config) # outer residual of x₀: independent of the solve
    apply_smoother!(setup.smoother, values, A, b, config.hardware)
    iterations, converged, reason = mixed_solve!(phiEqn.solver, A, b, values, setup, config, result.mesh)
    converged || _warn_unconverged(phiEqn, setup, component, reason, iterations, config)
    record_linear_solve!(phiEqn, setup, component, config, iterations)
    return res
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
function _warn_unconverged(eqn::ModelEquation, setup, component, reason, iterations, config)
    (; A, R, diag_nz) = eqn.equation
    (; backend, workgroup) = config.hardware
    kernel! = _sized(_initial_residual!, backend, workgroup, length(R))
    kernel!(R, _rowptr(A), _colval(A), _nzval(A), diag_nz, get_values(get_phi(eqn), component),
        _b(eqn, component))
    tag = _component_tag(component)
    _warn_unconverged(_solve_name(setup, tag), reason, iterations, norm(R),
        "‖D⁻¹(b - Ax)‖₂", setup, (:unconverged_solve, objectid(eqn.solver), tag))
end

_component_tag(::Nothing) = ""
_component_tag(::XDir) = "x component"
_component_tag(::YDir) = "y component"
_component_tag(::ZDir) = "z component"

# ‖D⁻¹(b - Ax₀)‖₂, leaving D⁻¹(b - Ax₀) in the scratch array R (scratch once `residual` has run), for
# CG's target and BiCGStab's shadow. GMRES and CGS take it from their own first residual
_initial_residual_norm!(solver, eqn, x0, b, x, config) = nothing
function _initial_residual_norm!(::Union{CgWorkspace,BicgstabWorkspace}, eqn, x0, b, x, config)
    (; A, R, diag_nz) = eqn.equation
    (; backend, workgroup) = config.hardware
    kernel! = _sized(_initial_residual!, backend, workgroup, length(R))
    kernel!(R, _rowptr(A), _colval(A), _nzval(A), diag_nz, x0, b)
    r0 = _like_workspace(x, R)
    sqrt(Krylov.kdotr(length(R), r0, r0))
end

# BiCGStab shadow vector D⁻¹(b - Ax₀), Krylov.jl's initial residual under M = D⁻¹ (as PETSc bcgs with
# Jacobi): its default c = b suits only a zero initial guess, and warm-started iterates degraded as
# steady runs converged
_shadow(solver, eqn, x) = (;)
_shadow(::BicgstabWorkspace, eqn, x) = (; c=_like_workspace(x, eqn.equation.R))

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

function explicit_relaxation!(phi, phi0, alpha, config)
    (; hardware) = config
    (; backend, workgroup) = hardware

    ndrange = length(phi)
    kernel! = _sized(explicit_relaxation_kernel!, backend, workgroup, ndrange)
    kernel!(phi, phi0, alpha)
    # KernelAbstractions.synchronize(backend)
    sync!(phi, phi.mesh, config) # self-syncing seam (no-op serial)
end

@kernel function explicit_relaxation_kernel!(phi, phi0, alpha)
    i = @index(Global)

    @inbounds begin
        phi[i] = phi0[i] + alpha*(phi[i] - phi0[i])
    end
end

## IMPLICIT RELAXATION KERNEL 

# Prepare variables for kernel and call
function implicit_relaxation!(
    phiEqn::E, field, alpha, component, config) where E<:ModelEquation
    (; hardware) = config
    (; backend, workgroup) = hardware

    # Extract sparse matrix properties and values
    A = _A(phiEqn)
    b = _b(phiEqn, component)
    colval = _colval(A)
    rowptr = _rowptr(A)
    nzval = _nzval(A)
    diag_nz = phiEqn.equation.diag_nz

    ndrange = length(b)
    kernel! = _sized(implicit_relaxation_kernel!, backend, workgroup, ndrange)
    kernel!(colval, rowptr, nzval, diag_nz, b, field, alpha)
    # KernelAbstractions.synchronize(backend)
end

@kernel function implicit_relaxation_kernel!(colval, rowptr, nzval, diag_nz, b, field, alpha)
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
    phiEqn::E, field, alpha, component, config) where E<:ModelEquation
    (; hardware) = config
    (; backend, workgroup) = hardware

    # Extract sparse matrix properties and values
    A = _A(phiEqn)
    b = _b(phiEqn, component)
    colval = _colval(A)
    rowptr = _rowptr(A)
    nzval = _nzval(A)
    diag_nz = phiEqn.equation.diag_nz

    ndrange = length(b)
    kernel! = _sized(_implicit_relaxation_diagdom!, backend, workgroup, ndrange)
    kernel!(colval, rowptr, nzval, diag_nz, b, field, alpha)
    # KernelAbstractions.synchronize(backend)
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


function setReference!(pEqn::E, pRef, cellID, config) where E<:ModelEquation
    if pRef === nothing
        return nothing
    else
        (; hardware) = config
        (; backend, workgroup) = hardware
        (; b, A) = pEqn.equation
        nzval = _nzval(A)
        colval = _colval(A)
        rowptr = _rowptr(A)

        ndrange = 1
        kernel! = _sized(_setReference!, backend, workgroup, ndrange)
        kernel!(nzval, colval, rowptr, b, pRef, cellID)
    end
end

@kernel function _setReference!(nzval, colval, rowptr, b, pRef, cellID)
    i = @index(Global)

    @inbounds begin
        cIndex = spindex(rowptr, colval, cellID, cellID)
        b[cellID] = nzval[cIndex]*pRef
        nzval[cIndex] += nzval[cIndex]
    end
end

function residual(eqn, component, config)
    (; A, R, Fx) = eqn.equation
    b = _b(eqn, component)
    values = get_values(get_phi(eqn), component)
    (; backend, workgroup) = config.hardware

    rowptr = _rowptr(A)
    colval = _colval(A)
    nzval = _nzval(A)
    ndrange = length(values)
    kernel! = _sized(_scaled_residual!, backend, workgroup, ndrange)
    kernel!(R, Fx, rowptr, colval, nzval, values, b)

    denominator = sum(Fx)
    denominator = ifelse(denominator > eps(denominator), denominator, one(denominator))
    Residual = sum(R) / denominator

    # Alternative: OpenFOAM normalised residual T1/(T2 + T3) (not optimised)
    return Residual
end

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
        R[i] = abs(b[i] - Ax)
        Fx[i] = abs(Dx)
    end
end

# halo-exchange seam: DistributedMesh method lives in Distribute; serial is a free no-op
@inline sync!(x, mesh::Union{Mesh2,Mesh3}, config) = nothing

# linear-solve seam: setup wraps each eqn so the body calls generic solve_equation!/
# solve_system!. Serial = identity; Distribute overrides for DistributedMesh (DistributedEqn +
# PETScSolver). Extra kwargs (petsc_options) are ignored serially.
wrap_eqn(eqn, mesh, setup, config; kwargs...) = eqn

# raw ModelEquation behind a (possibly wrapped) eqn: solver bodies assemble/discretise on the
# raw eqn but solve through the wrapper. Serial identity; Distribute unwraps DistributedEqn.
@inline unwrap_eqn(eqn) = eqn


# mesh-kind predicate: Distribute overrides for DistributedMesh. mesh is concrete in bodies so
# calls constant-fold — used to skip Krylov precond/workspace setup and rank-0-only reporting.
@inline is_distributed_mesh(mesh) = false

# true where solver progress/@info should print: always serial, only rank 0 when distributed
@inline is_report_rank(mesh) = true

# true on every rank if flag is true on any rank: serial identity, Distribute reduces over ranks
global_any(flag::Bool, mesh) = flag

# sum over ranks of a number or array (e.g. a patch integral): serial identity, Distribute reduces
global_sum(v, mesh) = v

# minimum over ranks (e.g. a global time step): serial identity, Distribute reduces
global_min(v, mesh) = v

# cells this rank updates and reduces over (owned cells first, then ghosts on a distributed mesh)
n_owned_cells(mesh) = length(mesh.cells)

# mesh-wide id of local cell i (its index in the undecomposed mesh): serial identity
global_cell_index(mesh, i) = i

function make_symmetric!(eqn, config)
    (; hardware) = config
    (; backend, workgroup) = hardware
    (; b, A) = eqn.equation
    mesh = get_phi(eqn).mesh
    (; faces) = mesh
    nzval = _nzval(A)
    colval = _colval(A)
    rowptr = _rowptr(A)

    nbfaces = mesh.boundary_cellsID |> length
    ndrange = length(faces) - nbfaces
    kernel! = _sized(_make_symmetric!, backend, workgroup, ndrange)
    kernel!(colval, rowptr, nzval, faces, nbfaces)
end

@kernel function _make_symmetric!(colval, rowptr, nzval, faces, nbfaces)
    i = @index(Global)
    fID = i + nbfaces

    face = faces[fID]
    (; ownerCells) = face
    # canonical row = min owner: on partitioned meshes owner1 may be a ghost whose CSR
    # row is garbage; coeff is symmetric so serial value is unchanged
    cID1 = min(ownerCells[1], ownerCells[2])
    cID2 = max(ownerCells[1], ownerCells[2])

    cIndex1 = spindex(rowptr, colval, cID1, cID2)
    cIndex2 = spindex(rowptr, colval, cID2, cID1)

    Apn = nzval[cIndex1]
    nzval[cIndex2] = Apn

end

# NEW SECTION: mixed precision on distributed meshes

# PETSc loads one scalar type per process: a Float32 PETSc library solves A·d = b - Ax for the correction
# while fields stay in the mesh's float type. r and d are PETSc's b and x for that solve.
struct MixedPETScSolver{S,V,R} <: AbstractDistributedSolver
    petsc::S
    nzval::V          # Float32 copy of A; owned rows are written
    r::R
    d::R
    w::R              # D⁻¹r, whose global norm the refinement checks
    n_owned::Int
    atol::Float64
    rtol::Float64     # requested; PETSc solves each correction to at most Solve._attainable_rtol
    name::String      # equation label and method, for reporting an unconverged refinement
    root::Bool
end

_distributed_solver(::FullPrecision, eqn, dmesh, setup; kwargs...) =
    PETScSolver(eqn, dmesh, setup; kwargs...)

_distributed_solver(p::Solve.AbstractMixedPrecision, eqn, dmesh, setup; kwargs...) =
    throw(ArgumentError("$p on a distributed mesh: PETSc has no $(Solve._storage_type(p)) build; use MixedF32()"))

function _distributed_solver(::MixedF32, eqn, dmesh, setup; kwargs...)
    T = Float32
    backend = get_backend(_nzval(_A(eqn)))
    n = getfield(dmesh, :partition).n_owned
    nzval = similar(_nzval(_A(eqn)), T)
    copyto!(nzval, _nzval(_A(eqn)))
    inner = @set setup.rtol = max(setup.rtol, Solve._attainable_rtol(MixedF32()))
    # with iterative refinement the outer loop reports, not each correction
    report = inner.rtol == setup.rtol
    petsc = PETScSolver(eqn, dmesh, inner; float_type=T, nzval, report, kwargs...)
    zeros_T() = KernelAbstractions.zeros(backend, T, n)
    comm = getfield(dmesh, :comm)
    MixedPETScSolver(petsc, nzval, zeros_T(), zeros_T(), zeros_T(), n, Float64(setup.atol), Float64(setup.rtol),
        Solve._solve_name(setup, get(kwargs, :label, "")),
        MPI.Comm_rank(comm) == 0)
end

checkpoint_state(s::MixedPETScSolver) = checkpoint_state(s.petsc)
restore_state!(s::MixedPETScSolver, data::NamedTuple) = restore_state!(s.petsc, data)

# as Solve.mixed_solve!: corrections until the global residual meets rtol, a single one unless rtol is
# below what Float32 attains; returns the total iterations and whether the target was met
function _solve_owned!(deqn::DistributedEqn{E,<:MixedPETScSolver}, result, component; fresh=true, renew=fresh) where E
    s = deqn.solver
    if _inner_rtol(s) == s.rtol
        _, its = _correct!(deqn, result, component, nothing; renew)
        return its, iszero(its) || pconverged(s.petsc)
    end
    rnorm, iterations = _correct!(deqn, result, component, 0.0; renew)
    target = Solve._stop_target(s.atol, s.rtol, rnorm)
    for _ ∈ 2:Solve.MAX_REFINEMENTS
        rnorm, its = _correct!(deqn, result, component, target)
        rnorm ≤ target && return iterations, true
        iterations += its
    end
    # the last correction is checked without solving again
    rnorm, _ = _correct!(deqn, result, component, target; solve=false)
    converged = rnorm ≤ target
    converged || (s.root && Solve._warn_unconverged(s.name, Solve._refinement_reason(), iterations,
        rnorm, "‖D⁻¹(b - Ax)‖₂", s, (:unconverged_solve, s.name)))
    iterations, converged
end

with_tolerances(s::MixedPETScSolver, setup) = (t = @set s.atol = Float64(setup.atol); @set t.rtol = Float64(setup.rtol))
_inner_rtol(s::MixedPETScSolver) = max(s.rtol, Solve._attainable_rtol(MixedF32()))

# one correction unless the global ‖D⁻¹(b - Ax)‖ meets target (`nothing`: the setup's own), stopping
# where the serial correction does; returns that norm and the iterations of the correction. Ghosts are
# refreshed first since r = b - Ax reads them
function _correct!(deqn, result, component, target; solve=true, renew=true)
    s, eqn = deqn.solver, deqn.eqn
    values = result.values
    exchange!(deqn.mesh, result)
    A = _A(eqn)
    launch!(Solve._mixed_residual!, s.n_owned,
        s.r, s.w, s.nzval, _rowptr(A), _colval(A), _nzval(A), eqn.equation.diag_nz, values, _b(eqn, component))
    rnorm = sqrt(MPI.Allreduce(Float64(sum(abs2, s.w)), +, _comm(deqn)))
    solve || return rnorm, 0
    Solve._skips_correction(rnorm, target, s) && (renew && owe_renewal!(s.petsc); return rnorm, 0)
    fill!(s.d, zero(eltype(s.d)))
    # PETSc keeps the matrix between corrections of one solve; s.r stays its right-hand side
    (isnothing(target) || iszero(target)) && passemble!(s.petsc, s.nzval, s.r; renew)
    atol_c, rtol_c = Solve._correction_tol(s.atol, _inner_rtol(s), target, rnorm)
    pset_tolerances!(s.petsc, atol_c, rtol_c, Solve._stop_target(atol_c, rtol_c, rnorm))
    psolve!(s.petsc, s.d)
    launch!(Solve._add_correction!, s.n_owned, values, s.d, one(eltype(values)))
    rnorm, piterations(s.petsc)
end

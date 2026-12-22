export PETScSolver

# implemented in XCALibrePETScExt; petsc_options is a string or a named tuple keyed by label
PETScSolver(args...; kwargs...) =
    error("PETScSolver requires the PETSc extension: add PETSc to your environment and `using PETSc`")

# copies owned rows of the local CSR and RHS into the solver's global system (values only)
function passemble! end

# the right-hand side alone, the matrix being that of the last solve
function prhs! end

# solves with guess x[1:n_owned] and writes the solution back into the owned entries
function psolve! end

# adjoint solve
function psolve_transpose! end

# Krylov iterations of the last solve
function piterations end

# whether the last solve met its tolerances
function pconverged end

# tolerances of the next solves; a target fixes the stopping value instead of taking it from r₀
function pset_tolerances! end

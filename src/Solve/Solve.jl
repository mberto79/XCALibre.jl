module Solve

using Adapt
using Krylov
using Statistics
using Printf
using SparseArrays
using LinearOperators
# using LDLFactorizations
using KernelAbstractions

using Atomix
using ILUZero
import KrylovPreconditioners as KP

using LinearAlgebra
using SparseMatricesCSR
using Krylov

using XCALibre.Multithread
using XCALibre.Multithread: _sized
import XCALibre.Multithread: XVector, _foreach_chunk, _reduce_chunks, _active_backend, _acc_type
using XCALibre.Mesh
using XCALibre.Fields
using XCALibre.ModelFramework
using XCALibre.Discretise

# using Reexport


include("Preconditioners/Preconditioners.jl")
include("Smoothers/Smoothers.jl")
include("Solve_1_Krylov_solvers.jl")
include("Solve_1_mixed_precision.jl")
include("Solve_1_api.jl")
include("Solve_2_lagged_terms.jl")
include("Solve_2_monitor.jl")
include("AMG/AMG.jl")
include("Solve_3_preconditioner_table.jl")

end

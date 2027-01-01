module Solve

using Adapt
using Krylov
using StaticArrays: SVector, SMatrix
using Statistics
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
using XCALibre.Multithread: plain
using ScopedValues: ScopedValue
import XCALibre.Multithread: nonvalue, XVector, _foreach_chunk, _chunk_sum, _chunk_dot, _active_backend, _acc_type, zeros_like
using XCALibre.Mesh
using XCALibre.Mesh: _check_index_capacity, refuse_derivatives
import XCALibre.Mesh: n_owned_cells, global_cell_index
using XCALibre.Fields
using XCALibre.Fields: arrays, parts
using XCALibre.ModelFramework
using XCALibre.ModelFramework: Sparsity, find_term, InSI, Removed08
import XCALibre.ModelFramework: Direction, Columns, XDir, YDir, ZDir, units, _nzval, _rowptr, _colval
using XCALibre.Discretise

# using Reexport


include("Preconditioners/Preconditioners.jl")
include("Smoothers/Smoothers.jl")
include("Solve_1_block_matrix.jl")
include("Solve_1_Krylov_solvers.jl")
include("Solve_1_mixed_precision.jl")
include("Solve_1_iterations.jl")
include("Solve_1_api.jl")
include("Solve_1_flexible.jl")
include("Solve_2_matrix_views.jl")
include("AMG/AMG.jl")
include("Solve_3_preconditioner_table.jl")

end

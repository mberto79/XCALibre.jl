module XCALibre

# using Krylov 
# export Bicgstab(), Cg(), Gmres()

using KernelAbstractions; export CPU
import Adapt: adapt; export adapt


include("Multithread/Multithread.jl")
include("Mesh/Mesh.jl")
include("UNV2/UNV2.jl")
include("UNV3/UNV3.jl")
include("FoamMesh/FoamMesh.jl")
include("Fields/Fields.jl")
include("ModelFramework/ModelFramework.jl")
include("TimeIntegration/TimeIntegration.jl")
include("Discretise/Discretise.jl")
include("Solve/Solve.jl")
include("Simulate/Simulate.jl")
include("Calculate/Calculate.jl")
include("Equations/Equations.jl")
include("Maths/Maths.jl")
include("IOFormats/IOFormats.jl")
include("ModelPhysics/ModelPhysics.jl")
include("ReferenceFrames/ReferenceFrames.jl")
include("Driver/Driver.jl")
include("Postprocess/Postprocess.jl")
include("Solvers/Solvers.jl")
include("Distribute/Distribute.jl")
include("Preprocess/Preprocess.jl")
include("Mesh/BlockMesher2D/BlockMesher2D.jl")
include("Testing/Testing.jl")

# what a case, a model or a package names is exported; the rest the modules export is for each other
const INTERNAL = (:T, :Across, :rotate, :PatchPair, :AbstractEquation, :Model, :ModelEquation, :ScalarEquation, :VectorEquation, :ScalarModel, :VectorModel, :XDir, :YDir, :ZDir,
    :get_phi, :get_values, :get_sparse_fields, :nzval_index, :spindex, :spindex_csc, :LAUNCH, :launch_settings, :PETSC_OPTIONS, :SOLVER_REGION,
    :wrap_eqn, :discretise!, :apply_boundary_conditions!, :solve_system!, :setReference!, :implicit_relaxation!, :implicit_relaxation_diagdom!,
    :Preconditioner, :set_preconditioner, :update_preconditioner!, :DILUprecon, :AMGRAPPlanCPU, :AMGHierarchy, :AMGLevel,
    :AMGWorkspace, :BlockMatrix, :BlockSystem, :block_vector, :set_block!, :set_component!, :add_component!, :get_component!, :solve_block!, :solve_from_zero!,
    :residual_sums!, :scaled_residuals, :AbstractDistributedSolver, :PETScSolver, :DistributedEqn, :DistributedScalarField, :DistributedVectorField,
    :Partition, :ProcessorPatch, :HaloExchange, :halo_exchange!, :build_dual_graph, :partition_cells, :extract_subdomain, :check_ghosts, :pdot,
    :pnorm, :pmean, :copy_to_cpu, :norm_static, :save_postprocessing, :attach_state!, :update_nueff!, :Compressibility, :compressibility!,
    :sum2, :dot2, :ScalarFloat, :law_reads_data, :unwrap, :VTKWriter2D, :VTKWriter3D, :AbstractDummyTurbulenceModel, :is_boundary,
    :in_cellgroup, :carries_derivatives, :VCycle, :AMGSymmetricSweep, :mu_high_fidelity_H2, :mu_high_fidelity_N2, :thermal_conductivity_H2,
    :thermal_conductivity_N2, :InterfaceFacets, :ldiv!, :total_boundary_faces, :convert_mesh_float, :global_cell_index, :check_kernel_args, :SparseXCSR,
    :is_report_rank, :limiter_ratio, :limiter_work, :green_gauss!, :least_squares!, :neighbour_sum!, :nonorthogonal_flux, :add_consistent!, :cross_matrix,
    :cell_normals!, :edge_normal, :face_polygons, :gauss_legendre, :FirstTouch, :allgather, :global_sum!,
    :calculate_surface_tension, :read_UNV3, :check_face_owners, :check_cell_face_nodes, :check_node_cells, :check_all_cell_faces, :check_boundary_faces)
for M ∈ (Multithread, Mesh, FoamMesh, Fields, ModelFramework, TimeIntegration, Discretise, Solve, Calculate, Equations, Maths, ModelPhysics, Simulate,
        Postprocess, ReferenceFrames, Driver, Solvers, Distribute, Preprocess, IOFormats, UNV3, UNV2, BlockMesher2D)
    @eval using .$(nameof(M))
    @eval export $(filter(n -> !(n ∈ INTERNAL || startswith(String(n), "_")), names(M))...)
end
export AMGSolver # deprecated, so `names` leaves it out

using StaticArrays, LinearAlgebra, SparseMatricesCSR, SparseArrays, LinearOperators
using ProgressMeter, Printf, Adapt

include("components.jl")
include("case.jl")
include("deprecations.jl")
include("precompile.jl")

end # module

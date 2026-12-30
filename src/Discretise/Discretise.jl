module Discretise

using Accessors
using SparseArrays
using StaticArrays
using Adapt
# using CUDA
using KernelAbstractions
using Atomix
using GPUArrays

using LinearAlgebra
using SparseMatricesCSR
using Statistics

using XCALibre.Multithread
using XCALibre.Multithread: stash!
using XCALibre.Mesh
using XCALibre.Mesh: orthogonal_coefficient, to_owner, to_partner, displacement, across, local_index, turns, weight_delta_e, owner_cells, check_face_groups, has_facegroup
using XCALibre.Fields
using XCALibre.Fields: read_ghosts!
import XCALibre.Fields: feature_rows, FeatureBuffer
using XCALibre.ModelFramework
using XCALibre.TimeIntegration
using XCALibre.TimeIntegration: ddt_diagonal, ddt_source, new_volume, old_volume, old_sum, stage_value
using XCALibre.ModelFramework: NamedValue, Stored, Deferred, unmarked, find_term, MissingMethodError, has_units, si_dimension, InSI, field_owner, field_range, scoped_name, turned_pairs
import XCALibre.ModelFramework: units, to_si, source_field
import XCALibre.ModelFramework: Divergence, Laplacian, checkpoint_state, restore_state!, contract, fields,
    begin_step!, source
# # using XCALibre.Energy


include("Discretise_0_types.jl")
include("Discretise_1_schemes.jl")
include("Discretise_2_assembly.jl")
include("Discretise_3_boundary_laws.jl")
include("Discretise_4_assign_boundaries.jl")
include("Discretise_5_apply_bcs.jl")
include("Discretise_6_boundary_data.jl")
include("Discretise_7_fit.jl")
include("Discretise_7_sources.jl")

include("boundary_conditions/1_boundary_interpolation.jl")

include("boundary_conditions/dirichlet.jl")
include("boundary_conditions/dirichletFunction.jl")
include("boundary_conditions/empty.jl")
include("boundary_conditions/neumann.jl")
include("boundary_conditions/traction.jl")
include("boundary_conditions/extrapolated.jl")
include("boundary_conditions/zerogradient.jl")
include("boundary_conditions/outlet.jl")
include("boundary_conditions/neumannFunction.jl")
include("boundary_conditions/periodic.jl")
include("boundary_conditions/symmetry.jl")
include("boundary_conditions/wall.jl")
include("boundary_conditions/rotating_wall.jl")
include("boundary_conditions/slip.jl")
include("boundary_conditions/robin.jl")
include("boundary_conditions/inletOutlet.jl")
include("Discretise_8_connections.jl")
include("Discretise_9_state_fluxes.jl")

end
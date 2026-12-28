module Equations

using Accessors
using Adapt
using KernelAbstractions
using LinearAlgebra
using Printf
using StaticArrays

using XCALibre.Multithread
using XCALibre.Multithread: Stash, stash!, unstash!, zeros_like, plain
using XCALibre.Mesh
using XCALibre.Mesh: owner_cells, local_index
using XCALibre.Fields
import XCALibre.Fields: in_precision
using XCALibre.Fields: face_normals, parts, part_names, field_kind, arrays, Track
using XCALibre.ModelFramework
using XCALibre.ModelFramework: Stored, Unbound, Coupled, Deferred, TermSum, unmarked, uniform, _terms, _sources, _model_kind, Sparsity, with_new_matrix, with_values, transpose_values!
using XCALibre.TimeIntegration
using XCALibre.TimeIntegration: previous_levels, implicit_scheme, keeps_rate, MultistageScheme, rate_part, ddt_weights, OldSum, ddt_diagonal, step_alphas, RKJST, stage_value, stage_densities, cell_dt,
    Increment, TimeHistory, integrated!, extrapolated!, held!, rate_source
using XCALibre.Discretise
using XCALibre.Solve
using XCALibre.Solve: anchor!, solve_from_zero!, residual, bound_setup, _scaled_residual, FlexibleGCR, flexible_solve!, global_norm, filled
import XCALibre.Discretise: patch_flux, assembly_source, _update_source!
import XCALibre.ModelFramework: find_term, checkpoint_state, restore_state!, sparsity, residual_scratch
import XCALibre.Multithread: nonvalue
import XCALibre.Calculate as Calculate
using XCALibre.Calculate: value_like, _each, _face_buffer, FromSolved, wall_distance_config, normal_distance!
using XCALibre.Simulate
import XCALibre.Simulate: mesh
import XCALibre.Solve: owned
using XCALibre.Simulate: region_mesh, case_name, region_clock, declared_view, register!, old, keep_rate!,
    restart_data!, lookup, registry_names, field_units, region_boundaries, registered_name, face_source, user_sources, source_keys, frame_flux, pooled
using XCALibre.ModelFramework: Lagged, registry_name, reads, field_owner
import XCALibre.ModelFramework: scoped_name, _scoped
using XCALibre.ModelFramework: TurnedPairs, turned_pairs
import XCALibre.Fields: feature_rows, FeatureBuffer, FieldName
using XCALibre.Discretise: check_bound, joins_cells, other_cell, cell_sources!, cell_constraints!, check_cell_sources, leaves_value, NonOrthogonal, TransposeStress, ElasticRest, NormalDiffusivity, CrossDiffusion,
    PointSource, coefficients, FunctionSource, FieldSource, SolvedPart, solved_part, update_sources!, source_coefficients!, has_cell_constraint,
    face_flux, state_jacobian, has_jacobian, patch_laws, OrientedFace, is_paired, pair_side, conductance, own_cell, other_cell, _own_face, explicit_share, scaled, shared, dependent, BoundaryFace, own_cell, _bounded_part, _add_flux, fold_terms, _assembled_sum, _explicit_sum, boundary_flux, _sum_terms, _cell_fold, _sources!, _with_diagonal, _assembly_sources, unconnected,
    ddt_scheme
using XCALibre.Calculate
using XCALibre.Calculate: _unfitted_faces, _in as _among, face_term!, pair_sum!, zero_boundary_faces!, with_condition, _fixes_value, face_work, cell_work
import XCALibre.Calculate: limit!, flux!

include("Equations_0_types.jl")
include("Equations_1_bind.jl")
include("Equations_2_solve.jl")
include("Equations_3_advance.jl")
include("Equations_4_adjoint.jl")
include("Equations_5_wall_distance.jl")
include("Equations_6_bindings.jl")
include("Equations_7_elimination.jl")
include("Equations_8_rates.jl")
include("Equations_9_explicit_reads.jl")
include("Equations_10_sources.jl")
include("Equations_11_features.jl")
include("Equations_12_flux_correction.jl")
include("Equations_13_tensors.jl")
include("Equations_13_system.jl")
include("Equations_13_newton.jl")
include("Equations_14_state.jl")
include("Equations_15_coupling.jl")

end

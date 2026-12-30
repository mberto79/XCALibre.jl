module Simulate

using XCALibre.Mesh
using XCALibre.Fields
import XCALibre.Fields: exchange!
using XCALibre.Fields: arrays, Track
using XCALibre.ModelFramework
using XCALibre.ModelFramework: Removed08, BinaryState, model_name
using XCALibre.TimeIntegration
using XCALibre.TimeIntegration: TimeHistory
import XCALibre.TimeIntegration: old, keep_rate!
using XCALibre.Discretise
using XCALibre.Solve: Schemes
import XCALibre.Discretise: patch_faces, received!, patch_values!, boundary_law, fields, iswall, impermeable, gives_value
using XCALibre.Discretise: at_foot, reconstruct, AbstractSide
using XCALibre.Discretise: bind_data, OtherSide, OnPatch, Here, respond, BoundaryFace, patch_data, add_patch_sum!
using XCALibre.Discretise: PatchView, BoundPatch, patch_cells
using XCALibre.Mesh: FaceMap, face_map, patch_ids, SurfaceFaces, is_side
import XCALibre.ModelFramework: linearise!, checkpoint_state, restore_state!, contract, set!
import XCALibre.Mesh: value_type
import XCALibre.Discretise: prepare_boundaries!
using Accessors: @set
using Adapt
using KernelAbstractions
using StaticArrays

using LinearAlgebra
using SparseMatricesCSR
using XCALibre.Multithread
import XCALibre.Multithread: nonvalue
import ScopedValues
import XCALibre.Solve: is_report_rank
import XCALibre.Solve: owned

include("Simulate_0_types.jl")
include("Simulate_1_region.jl")
include("Simulate_2_ranks.jl")
include("Simulate_3_interfaces.jl")
include("Simulate_4_ports.jl")
include("Simulate_5_register.jl")
include("Simulate_6_sources.jl")

end
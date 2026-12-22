module Simulate

using XCALibre.Mesh
using XCALibre.Fields
import XCALibre.Fields: exchange!
using XCALibre.Fields: arrays
using XCALibre.ModelFramework
using XCALibre.ModelFramework: first_pass, last_pass, Removed08, BinaryState
export Clock, StepData # defined with the Time terms that read them
using XCALibre.Discretise
import XCALibre.Discretise: patch_faces, received!, boundary_law, setup
using XCALibre.Discretise: bind_data, OtherSide, BoundaryFace, patch_data
using XCALibre.Discretise: PatchView
using XCALibre.Mesh: FaceMap, face_map, patch_ids
import XCALibre.ModelFramework: dependencies, checkpoint_state, restore_state!, contract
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
using XCALibre.Solve: is_report_rank
import XCALibre.Solve: owned

include("Simulate_0_types.jl")
include("Simulate_3_region.jl")
include("Simulate_4_ranks.jl")
include("Simulate_5_interfaces.jl")

end
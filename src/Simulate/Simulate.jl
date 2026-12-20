module Simulate

using XCALibre.Mesh
using XCALibre.Fields
import XCALibre.Fields: exchange!
using XCALibre.ModelFramework
using XCALibre.ModelFramework: first_pass, last_pass
export Clock, StepData # defined with the Time terms that read them
using XCALibre.Discretise
import XCALibre.Discretise: patch_faces
using XCALibre.Discretise: bind_data
import XCALibre.Discretise: prepare_boundaries!
using Accessors: @set
using Adapt
using KernelAbstractions
using StaticArrays

using LinearAlgebra
using SparseMatricesCSR
using XCALibre.Multithread
import XCALibre.Multithread: launch_settings, nonvalue
import ScopedValues
using XCALibre.Solve: is_report_rank
import XCALibre.Solve: owned

include("Simulate_0_types.jl")
include("Simulate_1_launch.jl")
include("Simulate_3_region.jl")
include("Simulate_4_ranks.jl")

end
module Simulate

using XCALibre.Mesh
using XCALibre.Fields
using XCALibre.ModelFramework
using XCALibre.ModelFramework: first_pass, last_pass
export Clock, StepData # defined with the Time terms that read them
using XCALibre.Discretise
using Adapt
using KernelAbstractions

using LinearAlgebra
using SparseMatricesCSR
using XCALibre.Multithread
import XCALibre.Multithread: launch_settings, nonvalue
import ScopedValues

include("Simulate_0_types.jl")
include("Simulate_1_launch.jl")
include("Simulate_3_region.jl")

end